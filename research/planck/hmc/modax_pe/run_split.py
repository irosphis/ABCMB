"""Use modax/Enzyme forces or pilot kicks, then a fresh physical ABCMB solve for MH."""

import argparse
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from dynamics import amplitude_coordinates, coordinates
from score import make_force, pullback

from .endpoint_plan import BATCH_SKIES, EVOLUTION_SIZES, FIVE_FIELD
from .stream import FULL_SKIES
from .direct_hmc import block, value_force
from .measure import begin, digest, measured, save, snapshot, timed
from .paired import positions
from .pilot_metric import limit_curvature, pilot
from .run_stream import advance
from .split_hmc import KICK_SCALE, contracted, grid_force, physical_pullback, split


def force_layout(*, inner_steps, join_values, group_pullback, adjoint_sky):
    """Choose where spectral columns are consumed in the standalone and orbit calls.

    A single trial score needs only one contraction. Nested orbits instead
    need all columns, but only within the chain group that owns the sky.
    """
    if inner_steps < 1 or (inner_steps > 1 and (not join_values or adjoint_sky)):
        raise ValueError("Use joined endpoints and explicit columns for nuisance substeps")
    if group_pullback and adjoint_sky:
        raise ValueError("Choose either grouped columns or the optical adjoint")
    local = group_pullback or (join_values and not adjoint_sky)
    return local, (local or adjoint_sky) and inner_steps == 1


def launch(
    args,
    report,
    device,
    joint,
    value,
    arrays,
    shift,
    decode,
    score,
    lowe,
    root,
    origin,
    compile_call,
    *,
    reference_force=None,
    ahead=None,
    pilot_rows=None,
    after=None,
):
    """Keep the two sets of projection arguments dynamic and reuse them over a full scan."""

    def physical(q):
        return decode(q + shift)

    def endpoint(z, b, table):
        x, ld = physical(z @ b.T)[:2]
        c = value(x[:, :6], table)
        return score(x, c), ld, x, c

    proposal = (
        value_force(joint, score, physical, independent=True, lowe=lowe)
        if reference_force is None
        else contracted(joint, physical)
    )
    if args.grid_kicks:
        proposal = grid_force(proposal)
    if args.tau_kick:
        from .kick_groups import gaussian_prefix

        trial_force = proposal
        center = jnp.asarray(origin)

        def proposal(z, *context):
            lp, g, *rest = trial_force(z, *context)
            return lp, gaussian_prefix(g, z, center), *rest

    root = jnp.asarray(root)
    z = jnp.zeros_like(shift)
    force_inputs, value_inputs = (z, root, arrays[0]), (z, root, arrays[1])
    baseline, report["target_build"] = compile_call(endpoint, value_inputs)
    (parts, ld, x, c), report["target_cost"] = timed(baseline, value_inputs, args.warm)
    del baseline
    logp = parts.sum(-1) + ld
    if not bool(jnp.isfinite(logp).all() & jnp.isfinite(c).all()):
        raise ArithmeticError("Invalid FP64 target")
    dummy = jnp.zeros_like(z)
    save(args.out, "initial", z=z, force=dummy, value=logp, parts=parts, x=x, c=c, ld=ld)
    state = jax.random.PRNGKey(args.seed), z, logp, dummy, parts
    if after is not None:
        state = (*state, c, jnp.asarray(0, jnp.int32))
    snapshot(args.out, report)
    first, report["force_build"] = compile_call(proposal, force_inputs)
    snapshot(args.out, report)
    trial, report["force"] = timed(first, force_inputs, args.warm)
    if ahead is not None:
        from .chain_groups import compare_schedule

        probe = np.linalg.solve(np.asarray(root), (pilot_rows - np.asarray(shift)).swapaxes(1, 2))
        check = compare_schedule(ahead, first, probe.swapaxes(1, 2), root, arrays[0])
        report["prefetch_check"] = check
        report["prefetch"] = check["used"]
        print(
            "Force prefetch saving in seconds, used",
            check["median_saving_s"],
            check["used"],
            flush=True,
        )
    del first
    if not all(np.isfinite(np.asarray(v)).all() for v in trial):
        raise ArithmeticError("Invalid physical force")
    np.testing.assert_allclose(trial[4], x, rtol=0, atol=1e-12)
    np.testing.assert_allclose(trial[3], ld, rtol=0, atol=1e-12)
    if reference_force is not None:
        expected = physical_pullback(z, root, physical)[2](reference_force)
        if args.tau_kick:
            # Compare only the six corrections applied by the orbit. Record the
            # discarded dynamical corrections with a separate physical scale.
            report["omitted_residual_rms_at_start"] = float(
                jnp.mean((expected[:, :3] - jnp.asarray(origin)[:, :3]) ** 2) ** 0.5
            )
            active = slice(3, 9)
            error = trial[1][:, active] - expected[:, active]
            report["active_error_at_start"] = dict(
                max_abs=float(jnp.max(jnp.abs(error))),
                relative=np.asarray(
                    jnp.linalg.norm(error, axis=1)
                    / jnp.maximum(jnp.linalg.norm(expected[:, active], axis=1), 1.0e-30)
                ).tolist(),
            )
        relative = jnp.linalg.norm(trial[1] - expected, axis=1) / jnp.maximum(
            jnp.linalg.norm(expected, axis=1), 1.0e-30
        )
        if not bool(jnp.isfinite(relative).all()):
            raise ArithmeticError("Nonfinite optical force comparison")
        report["initial_force_vs_columns"] = np.asarray(relative).tolist()
    report["initial_score_delta"] = np.asarray(trial[2] - parts).tolist()
    report["initial_whitened_force_rms"] = float(jnp.mean(trial[1] ** 2) ** 0.5)
    print(
        "Split warm force, target",
        report["force"]["median_s"],
        report["target_cost"]["median_s"],
        flush=True,
    )
    snapshot(args.out, report)

    if args.bounded_build:
        from .bounded_build import retire

        del trial
        retire("standalone force and score", report, ahead)
        snapshot(args.out, report)

    orbit = split(
        jnp.asarray(origin),
        lambda z, b, f, t: proposal(z, b, f),
        lambda z, b, f, t: endpoint(z, b, t),
    )
    if args.interleave:
        from .kick_groups import interleave

        orbit = interleave(
            jnp.asarray(origin),
            shift,
            args.chain_groups,
            decode,
            joint,
            value,
            score,
            lowe=lowe,
            adjoint=report["orbit_contracted"],
            join_values=args.join_values,
            grid_kicks=args.grid_kicks,
            inner_steps=args.inner_steps,
            separate_foreground=args.separate_foreground,
            tau_kick=args.tau_kick,
        )
    kernel = block(None, steps=args.steps, count=args.block, orbit=orbit, after=after)
    advance(args, report, state, (root, *arrays), kernel, device, physical, compile_call)


def run(args):
    from contextlib import nullcontext
    from .chain_groups import Ahead

    import os
    from .double_launch import compiler

    images = nullcontext()
    if args.modax_endpoint and args.phase_precision != "sss":
        overlay = os.environ.get("ABCMB_DOUBLE_OVERLAY")
        if not overlay:
            raise RuntimeError(
                "Use the stream launcher to create the isolated FP64 compiler overlay"
            )
        images = compiler(overlay)
    with images as finish, Ahead() if args.prefetch else nullcontext() as ahead:
        return _run(args, ahead, finish)


def _run(args, ahead, finish=None):
    import modax
    from endpoint import Endpoint
    from lowe_force import LowEForce
    from research.planck.hmc.operator.device.options import Evolution
    from target import build_target

    from .run_direct import compile_call
    from .split_model import build
    from .step_limit import describe

    modax.set_precision("single")
    out = args.out
    r = begin(out, "modax", ["blackjax", "modax-solvers", "numba-enzyme-cuda"])
    spec = json.loads((Path(__file__).parents[2] / "nuisance.json").read_text())
    names, center, scale, score, _ = build_target(args.data, spec)
    encode, decode = amplitude_coordinates(*coordinates(names, center, scale, spec), center, scale)
    lowe = LowEForce.read(args.data, names) if args.lowe_secant else None
    start, base, eigen, info = pilot(args.positions, encode, names, args.chains)
    _, fixture, _ = positions(args.positions, len(names), 4)
    independent = encode(fixture.reshape(-1, len(names))[info["excluded"] :])
    mean = independent.mean(axis=0)
    # Only the live-gradient scheduler consumes six batches of held-out
    # rows. A frozen response uses its own two scan orders and needs no
    # extra cosmologies, even for a population of 64 and 320 pilot rows.
    pilot_rows = None
    if ahead is not None and not args.pilot_kicks:
        pilot_rows = independent[: 6 * args.chains].reshape(6, args.chains, -1)
    shift = jnp.asarray(encode(start))
    rows = decode(shift)[0]
    np.testing.assert_allclose(start, rows, rtol=1e-12, atol=1e-12)
    r.update(
        kernel=describe(),
        ode_precision="double",
        diagnostic_precision=False,
        proposal_precision="single",
        endpoint="modax Rodas5P FP64" if finish is not None else "CUDA Rodas5P FP64",
        atomic_rates=True,
        integrator="split",
        interleave=args.interleave,
        kick_scale=KICK_SCALE if args.grid_kicks else None,
        pilot=info,
        seed=args.seed,
        names=names,
        center=center.tolist(),
        scales=scale.tolist(),
        components=["Plik", "Commander", "SimAll", "prior"],
        steps=args.steps,
        inner_steps=args.inner_steps,
        separate_foreground=args.separate_foreground,
        tau_kick=args.tau_kick,
        pilot_kicks=args.pilot_kicks,
        block=args.block,
        blocks=args.blocks,
        chains=args.chains,
        dt=args.dt,
        independent_rows=True,
        clock="ABCMB",
        completed=0,
        series=[],
        amplitude=True,
        lowE_force="one-bin secant" if lowe is not None else "omitted",
        endpoint_lowE="SimAll table",
        spectra="first orbit per block",
        lens_reconstruction=False,
    )
    if args.phase_precision:
        from .double_launch import TARGET
        from .phase_precision import policy

        if args.evolution_profile in FIVE_FIELD:
            from .growth_guard import kernel

            if args.phase_precision != "sss" or r["kernel"] != kernel():
                raise ValueError("Use the verified growth overlay and five-channel observer")
        elif r["kernel"]["source_sha256"] != TARGET:
            raise ValueError("Phase trials require the nominal selected-save value kernel")
        code = args.phase_precision
        r.update(
            phase_precision=code,
            precision_by_system=policy(code),
            ode_precision=code,
            diagnostic_precision=True,
            endpoint="modax Rodas5P " + code.upper(),
        )
    if r["kernel"]["max_step"] != 0.03:
        raise ValueError("Expected the isolated 0.03 ceiling")
    bank = None
    if args.pilot_bank is not None:
        from . import pilot_bank

        t = time.perf_counter()
        bank, r["pilot_bank"] = pilot_bank.for_population(
            args.pilot_bank, args.bank_sha256, r, rows, args.positions, encode
        )
        r["pilot_bank"]["load_s"] = time.perf_counter() - t
    snapshot(out, r)
    evolution = Evolution("rodas5p", align_events=True, descending=True, register_factors=True)
    r["external_ode"] = bank is not None and args.modax_endpoint
    design = None
    if EVOLUTION_SIZES.get(args.evolution_profile) == 164:
        from .mode_budget import DESIGN

        design = DESIGN
    solver, r["model_s"] = measured(
        lambda x: Endpoint(
            x, 512, evolution, atomic_rates=True, external_ode=r["external_ode"], node_design=design
        ),
        rows[:2, :6],
    )
    begin_host = time.perf_counter()
    proposal_force = make_force(score, lowe)
    local, r["orbit_contracted"] = force_layout(
        inner_steps=args.inner_steps,
        join_values=args.join_values,
        group_pullback=args.group_pullback,
        adjoint_sky=args.adjoint_sky,
    )
    compare_values = None
    if args.compare_values:
        from functools import partial
        from .value_cost import compare

        compare_values = partial(compare, rows, score)
    joint, value, arrays = build(
        solver,
        rows[:, :6],
        args,
        r,
        projection_force=proposal_force if args.adjoint_sky else None,
        group_force=proposal_force if local else None,
        double_compiler=finish,
        compare_values=compare_values,
        ahead=ahead,
    )
    r.update(
        host_setup_s=time.perf_counter() - begin_host,
        background_bytes_per_round=(
            (0 if args.pilot_kicks else args.chain_groups * r["force_host"]["bytes"] * args.steps)
            + r["value_groups"] * r["value_host"]["bytes"]
        ),
    )
    snapshot(out, r)
    print("Split setup", r["model_s"], r["host_setup_s"], flush=True)
    if bank is None:
        (c, jac), r["initial_joint"] = timed(jax.jit(joint), (rows[:, :6], arrays[0]), 0)
    else:
        if joint is not None or arrays[0] is not None:
            raise RuntimeError("Unexpected pilot device stage")
        c, jac = jax.device_put((bank["c"], bank["jac"]))
        r["initial_joint"] = None
    # The initial curvature and the spectral responses belong to the
    # derivative pilot. The FP64 target below always sees all live rows.
    anchors = rows[: len(c)]
    terms, gx, gc = proposal_force(anchors, c)
    grad = pullback(gx, gc, jac)
    if bank is not None:
        pilot_bank.check_scores(bank, terms, grad, scale)
        del bank
        r["pilot_bank"]["replayed"] = True
    for i in range(0, len(anchors), 4):
        sl = slice(i, i + 4)
        save(
            out,
            f"columns_{i:02d}",
            rows=anchors[sl],
            c=c[sl],
            jac=jac[:, sl],
            parts=terms[sl],
            grad=grad[sl],
        )
    (root, r["curvature"]), r["metric_s"] = measured(
        limit_curvature, shift[: len(anchors)], base, c, jac, decode, score
    )
    after = None
    if args.foreground or args.inner_steps > 1:
        from foreground import triangular_root

        root = np.asarray(triangular_root(root))
    if args.tau_kick and not np.all(root[:3, 3:] == 0):
        raise ValueError("An active coordinate affects an omitted physical parameter")
    if args.foreground:
        from .conditional_step import for_stream

        after = for_stream(args, r, names, center, spec, score, shift, encode, decode)
    origin = np.linalg.solve(root, (mean - np.asarray(shift)).T).T
    np.testing.assert_allclose(
        shift + origin @ root.T, np.broadcast_to(mean, shift.shape), rtol=0, atol=1e-11
    )
    save(
        out,
        "metric",
        root=root,
        x=rows,
        scale=scale,
        shift=shift,
        pilot_root=base,
        eigen=eigen,
        origin=origin,
        pilot_mean=mean,
    )
    r["metric_sha256"], r["origin_sha256"] = digest(root), digest(origin)
    snapshot(out, r)
    if args.pilot_kicks:
        from .pilot_launch import launch as run_pilot

        return run_pilot(
            args,
            r,
            solver.gpu,
            value,
            arrays[1],
            shift,
            decode,
            score,
            lowe,
            root,
            origin,
            compile_call,
            jac,
            after,
        )
    if args.bounded_build:
        from .bounded_build import retire

        del c, jac, terms, gx, gc
        retire("metric pilot", r, ahead)
        snapshot(out, r)
    launch(
        args,
        r,
        solver.gpu,
        joint,
        value,
        arrays,
        shift,
        decode,
        score,
        lowe,
        root,
        origin,
        compile_call,
        reference_force=grad if args.adjoint_sky or local else None,
        ahead=ahead,
        pilot_rows=pilot_rows,
        after=after,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("positions", type=Path)
    p.add_argument("--chains", type=int, choices=(2, 4, 8, 16, 32, 64), default=8)
    p.add_argument(
        "--chain-groups",
        type=int,
        choices=(1, 2, 4, 8),
        default=1,
        help="Bound one physical launch to a group of independent chains",
    )
    p.add_argument(
        "--prefetch",
        action="store_true",
        help="Prepare the following independent group on the CPU during a GPU evaluation",
    )
    p.add_argument(
        "--interleave",
        action="store_true",
        help="Carry the CPU queue across kicks and into the FP64 endpoint",
    )
    p.add_argument("--radial-families", type=int, choices=(2, 3), default=3)
    p.add_argument(
        "--reduce-waves",
        action="store_true",
        help="Integrate the angular spectra inside each bounded wave tile",
    )
    p.add_argument(
        "--wave-precision",
        choices=("float64", "float32"),
        default="float64",
        help="Precision for the shared coarse wave products after FP64 geometric interpolation",
    )
    p.add_argument(
        "--sweep-limber",
        action="store_true",
        help="Fuse the two Limber moments of a four-direction response in 16-time tiles",
    )
    p.add_argument(
        "--limber-blocks",
        action="store_true",
        help="Use sparse spline panels and stream the two linear lensing moments",
    )
    p.add_argument(
        "--angular-response",
        action="store_true",
        help="Share the two deflection responses across forward spectral columns",
    )
    p.add_argument(
        "--limber-moments",
        action="store_true",
        help="Use the primordial amplitude and tilt moments in the linear lensing potential",
    )
    p.add_argument(
        "--bounded-sky",
        action="store_true",
        help="Stream wave panels and Limber evaluations within the shared projector",
    )
    p.add_argument("--projection", choices=("moving", "linear", "shared"), default="linear")
    p.add_argument(
        "--grid-kicks",
        action="store_true",
        help="Stabilize interior force probes on a fixed binary grid in whitened coordinates",
    )
    p.add_argument(
        "--foreground",
        type=int,
        default=0,
        help="Draw this many conditional foreground candidates per chain on the retained FP64 sky",
    )
    p.add_argument(
        "--join-values",
        action="store_true",
        help="Coalesce pairs of force groups for the FP64 endpoint only",
    )
    p.add_argument(
        "--compare-values",
        action="store_true",
        help="Measure both FP64 engines and both full moving skies before sampling",
    )
    p.add_argument(
        "--modax-endpoint",
        action="store_true",
        help="Compile a separate double precision modax value kernel for Metropolis",
    )
    p.add_argument(
        "--group-pullback",
        action="store_true",
        help="Contract within each chain group (automatic with joined values and forward columns)",
    )
    p.add_argument(
        "--adjoint-sky",
        action="store_true",
        help="Propagate one optical cotangent per chain during physical kicks",
    )
    p.add_argument(
        "--endpoint-sky",
        choices=(*FULL_SKIES, *BATCH_SKIES),
        default="native",
        help="Full-angle moving FP64 projection for both sides of the Metropolis test",
    )
    p.add_argument("--groups", type=int, choices=(0, 1, 2, 4), default=0)
    p.add_argument("--width", type=int, choices=(2, 4, 8), default=2)
    p.add_argument("--wave-tiles", type=int, default=1)
    p.add_argument("--host-workers", type=int, choices=(1, 2, 4), default=1)
    p.add_argument(
        "--emit-sources",
        action="store_true",
        help="Return four optical sources and the matter field per wave tile in the force path",
    )
    p.add_argument(
        "--compare-saves",
        action="store_true",
        help="Pair both moving-output schedules at identical starting cosmologies before HMC",
    )
    p.add_argument(
        "--merge-saves",
        action="store_true",
        help="Apply each moving-output sensitivity correction once after combining intervals",
    )
    p.add_argument(
        "--early-system",
        action="store_true",
        help="Use the reduced early hierarchy for forces only",
    )
    p.add_argument(
        "--force-time",
        choices=("log", "radiation", "horizon"),
        default="log",
        help="Select an integration coordinate for kicks only",
    )
    p.add_argument(
        "--late-tau",
        action="store_true",
        help="Delay the fourth thermal derivative until reionization",
    )
    p.add_argument(
        "--saha-panels",
        action="store_true",
        help="Batch independent post-Saha corrections on the CPU during the force only",
    )
    p.add_argument(
        "--force-cells",
        type=int,
        choices=(0, 2, 4, 8, 16),
        default=0,
        help="Gauss nodes per interval for conformal time and optical depth in the force only",
    )
    p.add_argument(
        "--adaptive-followers",
        action="store_true",
        help="Release the response step ceiling only during the two full-hierarchy phases",
    )
    p.add_argument(
        "--passive-tau",
        choices=("apply", "measure"),
        help="Omit inactive optical-depth copies with anchored steps. Measure also checks pilot histories",
    )
    p.add_argument(
        "--quiet-tau",
        action="store_true",
        help="Skip certified zero perturbation tangents on independent, untiled rows",
    )
    p.add_argument(
        "--sensitivity-budget",
        type=int,
        default=0,
        help="Primal plus tangent state budget per thread, or zero for one direction per thread",
    )
    p.add_argument(
        "--steps",
        type=int,
        default=2,
        help="Physical kicks before the value-only endpoint",
    )
    p.add_argument(
        "--inner-steps",
        type=int,
        default=1,
        help="Nuisance substeps per slow drift, sharing one physical sky and six derivatives",
    )
    p.add_argument(
        "--separate-foreground",
        action="store_true",
        help="Move nine whitened coordinates by HMC and refresh the other 18 conditionally",
    )
    p.add_argument(
        "--pilot-bank", type=Path, help="Frozen physical derivative data for pilot kicks only"
    )
    p.add_argument("--bank-sha256", help="Required content digest of the pilot bank")
    p.add_argument(
        "--common-grid",
        action="store_true",
        help="Rescaled high-wave quadrature, native long waves and per-row moving fallback",
    )
    p.add_argument(
        "--foreground-means",
        action="store_true",
        help="Save symmetrized means for the 18 Plik foreground amplitudes with --multiple-try",
    )
    p.add_argument(
        "--multiple-try",
        action="store_true",
        help="Use the whole independent Plik candidate pool and its reverse MH correction",
    )
    p.add_argument(
        "--phase-precision",
        choices=("dss", "sss"),
        help="Experimental ODE precision by regime (pre-fluid, fluid, streaming). Changes the numerical target.",
    )
    p.add_argument(
        "--single-tables",
        action="store_true",
        help="Use FP32 radial tables and products at common-grid endpoints only",
    )
    p.add_argument(
        "--pipeline-blocks",
        choices=("apply", "measure"),
        help="Overlap the first thermal group with the previous block, or measure in ABBA order",
    )
    p.add_argument(
        "--pipeline-rounds",
        choices=("apply", "measure"),
        nargs="?",
        const="apply",
        help="Stage the next independent group across rounds within a single checkpoint block",
    )
    p.add_argument(
        "--linear-response",
        action="store_true",
        help="Vary the proposal response over six physical coordinates using the frozen pilot",
    )
    p.add_argument(
        "--pilot-kicks",
        action="store_true",
        help="Kick at the two ends with fixed pilot derivatives and one fresh physical solve",
    )
    p.add_argument(
        "--tau-kick",
        action="store_true",
        help="Advance one tau ODE tangent at the kick and analytically rotate the first three coordinates",
    )
    p.add_argument("--dt", type=float, default=0.58)
    p.add_argument("--block", type=int, default=8)
    p.add_argument("--blocks", type=int, default=4)
    p.add_argument(
        "--resume-from",
        type=Path,
        help="Import a verified prefix from a previous out/stream directory",
    )
    p.add_argument("--warm", type=int, default=2)
    p.add_argument("--lowe-secant", action="store_true")
    p.add_argument("--seed", type=int, default=600191)
    from .endpoint_plan import TABLE_SKIES, check_frame, check_spline, frame_option, spline_option

    spline_option(p)
    frame_option(p)
    p.add_argument(
        "--bounded-build",
        action="store_true",
        help="Retain compiled CPU pairs and release one-use JAX caches in a dedicated worker",
    )
    args = p.parse_args()
    if args.pipeline_blocks and args.pipeline_rounds != "apply":
        p.error("Use --pipeline-rounds apply for previews across checkpoints")
    if args.bounded_build and (args.pilot_kicks or args.pilot_bank is not None):
        p.error("The bounded build applies to live kicks only")
    check_spline(p, args)
    check_frame(p, args)
    if (
        not np.isfinite(args.dt)
        or min(args.dt, args.steps, args.blocks, args.warm, args.block, args.wave_tiles) <= 0
    ):
        p.error("Require positive finite step and counts")
    try:
        force_layout(
            inner_steps=args.inner_steps,
            join_values=args.join_values,
            group_pullback=args.group_pullback,
            adjoint_sky=args.adjoint_sky,
        )
    except ValueError as error:
        p.error(str(error))
    if args.force_cells and not args.late_tau:
        p.error("Cell quadrature for the force requires --late-tau")
    if args.sensitivity_budget < 0 or args.sensitivity_budget == 1:
        p.error("The state budget must be zero or at least two")
    if args.foreground_means and not args.multiple_try:
        p.error("Use --foreground-means with --multiple-try")
    if args.multiple_try and args.foreground <= 0:
        p.error("Use positive --foreground with --multiple-try")
    if args.measure_width and not (
        args.chain_groups * 16 == args.chains and args.evolution_profile in FIVE_FIELD
    ):
        p.error("Use --measure-width for 32-row five-field endpoints")
    if args.phase_precision and not (
        args.pilot_bank is not None
        and args.common_grid
        and args.single_tables
        and args.endpoint_sky in TABLE_SKIES
        and args.modax_endpoint
        and (
            args.chain_groups * 8 == args.chains
            or (args.chain_groups * 16 == args.chains and args.evolution_profile in FIVE_FIELD)
        )
    ):
        p.error(
            "Phase trials need a pilot bank, 16-row or five-field 32-row endpoints "
            "and ordered compact FP32 tables"
        )
    if args.single_tables and not args.common_grid:
        p.error("--single-tables requires --common-grid")
    if args.common_grid and (
        args.pilot_bank is None or not args.endpoint_sky.startswith("ordered-")
    ):
        p.error(
            "The alternate quadrature requires a verified pilot bank and an ordered angular method"
        )
    if args.pipeline_rounds and args.pilot_bank is None:
        p.error("Cross-round prefetch requires a frozen pilot")
    if args.chains >= 32 and args.pilot_bank is None:
        p.error("Use the wider population with a verified derivative bank")
    if args.linear_response and not (args.pilot_kicks and args.chains in (16, 32, 64)):
        p.error("Use a 16-point physical response pilot for --linear-response")
    if (args.pilot_bank is None) != (args.bank_sha256 is None):
        p.error("Provide both --pilot-bank and --bank-sha256")
    if args.pilot_bank is not None and not (
        args.pilot_kicks
        and args.modax_endpoint
        and args.saha_panels
        and args.chains in (16, 32, 64)
        and args.join_values
        and args.projection == "shared"
    ):
        p.error("Use a stored bank with 16, 32 or 64 pilot-kick chains and the modax endpoint")
    if args.pilot_kicks and (
        not args.separate_foreground
        or args.steps != 1
        or args.tau_kick
        or args.grid_kicks
        or args.interleave
        or args.adjoint_sky
        or args.compare_saves
        or args.compare_values
    ):
        p.error(
            "Pilot kicks require one separate foreground step without interleaving or grid probes"
        )
    if args.separate_foreground and (
        not (args.interleave or args.pilot_kicks) or args.foreground <= 0 or args.inner_steps != 1
    ):
        p.error("Use --interleave or --pilot-kicks, positive --foreground and one inner step")
    if args.tau_kick and not (
        args.separate_foreground
        and args.join_values
        and args.late_tau
        and args.reduce_waves
        and args.limber_blocks
        and args.projection == "shared"
        and not (args.quiet_tau or args.adjoint_sky or args.emit_sources or args.compare_saves)
    ):
        p.error("Use a joined shared-wave core orbit with delayed tau and reduced lensing blocks")
    if args.foreground < 0:
        p.error("Use a nonnegative conditional foreground count")
    # A bank removes the force solve. Keep the independent endpoint
    # groups even so two virtual force groups share one physical solve.
    if args.pilot_bank is not None:
        from .endpoint_plan import EndpointPlan

        try:
            plan = EndpointPlan.from_groups(args.chains, args.chain_groups)
            plan.validate(
                rolling=bool(args.pipeline_rounds),
                prefetch=args.prefetch,
                common=args.common_grid,
                evolution=args.evolution_profile,
            )
        except ValueError as exc:
            p.error(str(exc))
        layout = True
    else:
        layout = args.chains == 16 and args.chain_groups == 4
    if args.join_values and (
        not layout or not (args.interleave or args.pilot_kicks) or args.groups
    ):
        p.error("Join four groups of 16 live chains, or select a supported frozen-bank layout")
    if args.interleave and not args.prefetch:
        p.error("Interleaving needs the ordered chain-group producer (--prefetch)")
    if args.prefetch and args.chain_groups == 1:
        p.error("Prefetch needs at least two independent chain groups")
    if args.pilot_bank is None and (
        args.chains % args.chain_groups or args.chains // args.chain_groups not in (2, 4, 8)
    ):
        p.error("Use two, four or eight live force rows per group")
    if (args.chains // args.chain_groups) % args.width or (args.groups and args.wave_tiles != 1):
        p.error("Projection width must divide the batch. Grouping requires untiled evolution.")
    if (
        args.limber_moments or args.limber_blocks or args.angular_response
    ) and args.projection != "shared":
        p.error("The lensing moment and response options require the shared projection")
    if args.sweep_limber and (
        not args.bounded_sky
        or not args.limber_blocks
        or args.adjoint_sky
        or args.tau_kick
        or args.pilot_kicks
    ):
        p.error("Use the time sweep with bounded shared Limber blocks and four live directions")
    if args.bounded_sky and args.projection != "shared":
        p.error("Panel and Limber streaming require the shared projection")
    if args.compare_values and (
        not args.modax_endpoint or args.endpoint_sky != "paired" or args.chain_groups not in (2, 4)
    ):
        p.error("Paired value comparison needs a modax FP64 endpoint, paired sky and 2 or 4 groups")
    if args.adjoint_sky and args.projection != "shared":
        p.error("The optical adjoint requires the shared projection")
    if args.reduce_waves and (not args.bounded_sky or args.adjoint_sky):
        p.error("In-tile integration needs the bounded forward projection")
    if args.wave_precision == "float32" and args.radial_families != 2:
        p.error("Single wave products require two radial families")
    if args.radial_families == 2 and args.projection != "shared":
        p.error("Two radial families require the shared projection")
    if args.emit_sources and args.projection == "moving":
        p.error("Tile source emission needs the linear or shared projection")
    if args.adaptive_followers and args.force_time != "log":
        p.error("Use adaptive followers with log scale factor")
    if (args.passive_tau or args.adaptive_followers) and (
        not (args.early_system and args.late_tau and args.join_values)
        or args.tau_kick
        or args.pilot_kicks
        or args.quiet_tau
        or args.wave_tiles != 1
        or args.sensitivity_budget
        or args.groups
        or args.emit_sources
        or args.compare_saves
    ):
        p.error(
            "Use these response controls with an untiled four-direction anchored split proposal"
        )
    if args.quiet_tau and (args.sensitivity_budget or args.wave_tiles != 1 or args.groups):
        p.error("Quiet optical depth needs independent directions and the full untiled output grid")
    run(args)
