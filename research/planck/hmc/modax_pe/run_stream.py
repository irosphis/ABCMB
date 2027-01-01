"""Sample in parallel with a direct modax solve at every BlackJAX drift. FP64 is the default."""

import argparse
import json
import time
from dataclasses import asdict, replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from dynamics import amplitude_coordinates, coordinates
from score import make_force, pullback

from .stream import FULL_SKIES
from .direct_hmc import block, column_force, value_force
from .measure import begin, digest, measured, save, snapshot, timed
from .pilot_metric import limit_curvature, pilot
from .roundtrip import audit, instrument


def save_block(out, index, carry, trace, x, *, previous_sky=None):
    """Keep all proposals, including rejected orbits. Retain one orbit of skies per block."""
    if not bool(jnp.all(jnp.isfinite(trace["c"]))):
        raise ArithmeticError("Nonfinite projected spectra")
    skies = {k: trace[k][0] for k in ("trial", "parts", "c")}
    cache = {}
    if "fg_valid" in trace:
        if previous_sky is None or len(carry) not in (7, 8):
            raise ArithmeticError("Missing retained sky in the foreground transition")
        if not bool(trace["fg_valid"].all()):
            from .conditional_step import CHECKS

            step, row = np.argwhere(~np.asarray(trace["fg_valid"]))[0]
            code = int(trace["fg_check"][step, row])
            reason = [name for i, name in enumerate(CHECKS) if code & (1 << i)]
            residual = np.asarray(trace["fg_residual"])[step, row]
            raise ArithmeticError(
                f"Failed foreground checks {reason} at block {index}, step {step}, chain {row}. "
                f"Fixed, decoded and low-multipole residuals {residual.tolist()}"
            )
        current = jnp.where(trace["accepted"][0, :, None, None], skies["c"][-1], previous_sky)
        for k, extra in (
            ("trial", trace["fg_y"][0]),
            ("parts", trace["fg_raw"][0]),
            ("c", current),
        ):
            skies[k] = jnp.concatenate([skies[k], extra[None]], axis=0)
        cache = dict(retained_c=carry[5], iteration=carry[6])
        if len(carry) == 8:
            cache["retained_columns"] = carry[7]
    save(out, f"sky_{index:04d}", **skies)
    save(out, f"block_{index:04d}", x=x, **{k: t for k, t in trace.items() if k != "c"})
    save(
        out,
        "checkpoint",
        key=carry[0],
        z=carry[1],
        value=carry[2],
        force=carry[3],
        parts=carry[4],
        block=index,
        **cache,
    )


def sample(
    args,
    report,
    device,
    joint,
    sky_args,
    shift,
    decode,
    score,
    lowe,
    root,
    staged,
    compile_call,
    *,
    after=None,
    ahead=None,
    pilot_rows=None,
    drift_services=None,
    rotation_origin=None,
):
    """Include all spectra in the compiled computation. Copy selected skies to disk."""
    out = args.out
    root = jnp.asarray(root)

    def physical(q):
        return decode(q + shift)

    fn = (
        column_force(joint, score, physical, lowe=lowe, retain_columns=after is not None)
        if args.column_pullback
        else value_force(joint, score, physical, independent=True, lowe=lowe)
    )
    z = jnp.zeros_like(shift)
    context = (root, *sky_args)
    first, report["force_build"] = compile_call(fn, (z, *context))
    result, report["force"] = timed(first, (z, *context), args.warm)
    value, g, parts, ld, x, c, *columns = result
    if ahead is not None:
        from .chain_groups import compare_schedule

        probe = np.linalg.solve(np.asarray(root), (pilot_rows - np.asarray(shift)).swapaxes(1, 2))
        check = compare_schedule(ahead, first, probe.swapaxes(1, 2), *context)
        report.update(prefetch_check=check, prefetch=check["used"])
        print("Live force CPU overlap, median saving", check["median_saving_s"], flush=True)
    del first
    reference, baseline = staged
    (_, logdet), pb = jax.vjp(lambda q: physical(q @ root.T)[:2], z)
    (wanted,) = pb((baseline, jnp.ones_like(ld)))
    err = jnp.linalg.norm(g - wanted, axis=1) / jnp.linalg.norm(wanted, axis=1)
    report["stage_to_force_relative"] = np.asarray(err).tolist()
    report["stage_to_force_components"] = np.asarray(parts - reference).tolist()
    np.testing.assert_allclose(ld, logdet, rtol=0, atol=1e-11)
    np.testing.assert_allclose(value, parts.sum(-1) + ld, rtol=0, atol=1e-10)
    if (
        not bool(jnp.isfinite(err).all())
        or float(jnp.max(err)) > 0.02
        or float(jnp.max(abs(parts - reference))) > 0.02
    ):
        raise ArithmeticError("Inspect changed physical derivatives or scores")
    save(
        out, "initial", z=z, force=g, x=x, ld=ld, c=c, value=value, parts=parts, staged_force=wanted
    )
    snapshot(out, report)
    print(
        "Direct joint",
        report["force"]["median_s"],
        "max force discrepancy",
        float(err.max()),
        flush=True,
    )
    state = (jax.random.PRNGKey(args.seed), z, value, g, parts)
    if after is not None:
        if len(columns) != 1:
            raise ValueError("Need the six current columns before conditional updates")
        state = (*state, c, jnp.asarray(0, jnp.int32), columns[0])
    control = None
    if rotation_origin is not None:
        from .live_rotation import orbit

        kernel = block(
            None, steps=1, count=args.block, after=after, orbit=orbit(fn, rotation_origin)
        )
    elif getattr(args, "drift_queue", False):
        from .drift_queue import trajectory

        if ahead is None or drift_services is None or after is None:
            raise ValueError("Cross-drift overlap requires grouped direct derivatives")
        travel = trajectory(
            *drift_services, decode, shift, score, lowe=lowe, width=report["group_size"]
        )
        kernel = block(None, steps=args.steps, count=args.block, after=after, drift_queue=travel)
        report["drift_queue"] = True
        if args.drift_queue == "measure":
            control = block(fn, steps=args.steps, count=args.block, after=after)
    else:
        kernel = block(fn, steps=args.steps, count=args.block, after=after)
    advance(
        args, report, state, context, kernel, device, physical, compile_call, round_control=control
    )


def advance(
    args, report, state, context, kernel, device, physical, compile_call, *, round_control=None
):
    """Run a complete warm scan with checkpointed history and a fresh reverse block."""
    from .continuation import recover, seal

    out = args.out
    first, state = recover(args, report, state, device)
    compare_from = state if round_control is not None else None
    root = context[0]
    dt = jnp.asarray(args.dt, dtype=state[1].dtype)
    scan, disabled = instrument(kernel, state, args.block)
    block_mode = getattr(args, "pipeline_blocks", None)
    frame_rounds = getattr(args, "warm_frame", 0)
    if frame_rounds:
        from .active_frame import freeze, initial

        rotating = report.get("integrator") == "live_rotation"
        fits_frame = report.get("pipeline_rounds") or rotating
        if block_mode or not fits_frame or round_control is not None:
            raise ValueError("The active frame needs a drained checkpoint between groups")
        report["frame_rounds"] = frame_rounds
        # Pass a dynamic PyTree with constant shapes throughout warmup
        # and sampling. The None slot disables cross-checkpoint previews.
        context = (*context, None, jax.device_put(initial(), device))
    if block_mode:
        from .chain_groups import block_request

        if not report.get("pipeline_rounds") or round_control is not None:
            raise ValueError("Block previews require the rolling production kernel")
        report["pipeline_blocks"] = block_mode
        # Diagnostics and the final block must drain the queue. Pass
        # the bit as data so both orders reuse this same executable.
        linked = (*context, jnp.asarray(True), disabled)
        context = (*context, jnp.asarray(False))
    context = (*context, disabled)
    runner, report["scan_build"] = compile_call(scan, (state, dt, *context))
    if report.get("build_releases"):
        from .bounded_build import resident

        report["scan_build"]["host_KiB"] = resident()
    snapshot(out, report)

    @jax.jit
    def finite(carry, path):
        return jax.tree.reduce(
            jnp.logical_and, jax.tree.map(lambda v: jnp.isfinite(v).all(), (carry, path))
        )

    for i in range(first, args.blocks):
        if frame_rounds and i == max(first, frame_rounds // args.block):
            frame, report["warm_frame"] = freeze(
                out,
                frame_rounds,
                args.block,
                args.chains,
                resume=args.resume_from if first * args.block > frame_rounds else None,
            )
            context = (*context[:-2], jax.device_put(frame, device), disabled)
            print("Active frame frozen for all subsequent rounds", i * args.block, flush=True)
        before = state
        counters = report.get("host_counters", [])
        previous = [dict(d) for d in counters]
        send = bool(block_mode and i + 1 < args.blocks and block_request(block_mode, i + 1))
        inputs = linked if send else context
        (state, trace), record = timed(runner, (state, dt, *inputs))
        if block_mode:
            record.update(new_worker=i == first, send_next=send)
        if counters:
            record["host"] = [
                {k: now[k] - start[k] for k in now}
                for now, start in zip(counters, previous, strict=True)
            ]
        if any(t.devices() != {device} for t in jax.tree.leaves((state, trace))):
            raise RuntimeError("All retained state and trace arrays must be on the selected device")
        if not bool(finite(state, trace)):
            raise ArithmeticError("Nonfinite trajectory or endpoint score")
        kept = physical(trace["z"] @ root.T)[0]
        save_block(out, i, state, trace, kept, previous_sky=before[5] if len(before) >= 7 else None)
        if "fg_accept" in trace:
            record.update(
                fg_accept=int(trace["fg_accept"].sum()),
                fg_empty=int((trace["fg_count"] == 0).sum()),
                fg_max_delta=float(jnp.max(abs(trace["fg_delta"]))),
                fg_max_residual=np.asarray(trace["fg_residual"]).max((0, 1)).tolist(),
                fg_rounded_fixed=int(np.count_nonzero(np.asarray(trace["fg_residual"])[..., 0])),
            )
        record.update(
            accept=int(jnp.sum(trace["accepted"])),
            max_abs_delta=float(jnp.max(abs(trace["delta"]))),
        )
        seal(out, i, record)
        report["series"].append(record)
        report["completed"] += args.block
        snapshot(out, report)
        print(
            "Direct block",
            report["completed"],
            "of",
            args.block * args.blocks,
            "seconds",
            round(record["first_s"], 3),
            "accepted",
            record["accept"],
            "max ratio",
            round(record["max_abs_delta"], 3),
            flush=True,
        )
    report["end"] = time.time()
    snapshot(out, report)
    report["reverse"] = audit(out, runner, before, dt, context, trace, first_sky=True)
    snapshot(out, report)
    if round_control is not None:
        from .round_pipeline import compare

        schedule = None
        if report.get("drift_queue"):
            schedule = (report["chain_groups"], args.steps, report["prefetch"])
        report["drift_comparison" if schedule else "round_comparison"] = compare(
            runner,
            round_control,
            args.block,
            compare_from,
            before,
            dt,
            context,
            compile_call,
            report["host_counters"],
            drift=schedule,
        )
        snapshot(out, report)


def run(args):
    if args.chains > 8:
        from .chain_groups import Ahead

        if not getattr(args, "live_band", False):
            raise ValueError("Use --live-band for grouped direct HMC")
        with Ahead() as service:
            return _run(args, service)
    return _run(args)


def _run(args, ahead=None):
    import modax
    from endpoint import Endpoint
    from lowe_force import LowEForce
    from target import build_target

    from .live import settings
    from .run_direct import compile_call
    from .step_limit import describe
    from .stream import build

    single = args.ode_precision == "single"
    precision = "single" if single else "double"
    modax.set_precision(precision)
    out = args.out
    r = begin(out, "modax", ["blackjax", "modax-solvers", "numba-enzyme-cuda"])
    target = json.loads((Path(__file__).parents[2] / "nuisance.json").read_text())
    names, center, scale, score, _ = build_target(args.data, target)
    encode, decode = amplitude_coordinates(
        *coordinates(names, center, scale, target), center, scale
    )
    lowe = LowEForce.read(args.data, names) if args.lowe_secant else None
    start, base, eigen, info = pilot(args.positions, encode, names, args.chains)
    pilot_rows = None
    if ahead is not None:
        from .paired import positions

        _, fixture, _ = positions(args.positions, len(names), 4)
        lo = info["excluded"]
        rows = fixture.reshape(-1, len(names))[lo : lo + 4 * args.chains]
        pilot_rows = encode(rows).reshape(4, args.chains, -1)
    shift = jnp.asarray(encode(start))
    rows = decode(shift)[0]
    np.testing.assert_allclose(start, rows, rtol=1e-12, atol=1e-12)
    kernel_info = describe()
    if getattr(args, "live_band", False):
        from . import band_force, live_band

        live_band.check(args)
        if bool(kernel_info.get("shared_steps")) != getattr(args, "shared_steps", False):
            raise ValueError("Shared step setting must agree with the prepared CUDA overlay")
        opts = band_force.options(kernel_info, passive_tau=bool(getattr(args, "passive_tau", None)))
    else:
        rolled = kernel_info.get("stages") == "rolled"
        opts = replace(
            settings("reduced", precision=precision),
            early_system=args.early_system or kernel_info.get("coupling") == "early_channels",
            stage_loop=rolled,
            fused=not rolled,
            lu="fp32" if args.ode_precision != "double" else "fp64",
            split_quotients=single,
            scan_phases=True,
            max_directions_per_thread=1,
            wave_tiles=args.wave_tiles,
            merge_saves=args.merge_saves,
        )
    r.update(
        kernel=kernel_info,
        ode_precision=args.ode_precision,
        endpoint_sky=args.endpoint_sky,
        angular_response=args.angular_response,
        host_workers=args.host_workers,
        atomic_rates=args.atomic_rates,
        diagnostic_precision=args.ode_precision != "double",
        options=asdict(opts),
        pilot=info,
        seed=args.seed,
        names=names,
        center=center.tolist(),
        scales=scale.tolist(),
        components=["Plik", "Commander", "SimAll", "prior"],
        steps=args.steps,
        block=args.block,
        blocks=args.blocks,
        chains=args.chains,
        dt=args.dt,
        independent_rows=True,
        column_pullback=args.column_pullback,
        clock="ABCMB",
        completed=0,
        series=[],
        amplitude=True,
        lowE_force="one-bin secant" if lowe is not None else "omitted",
        endpoint_lowE="SimAll table",
        spectra="first orbit per block",
        lens_reconstruction=False,
    )
    if r["kernel"]["max_step"] != 0.03:
        raise ValueError("Expected the isolated 0.03 ceiling")
    snapshot(out, r)
    drift_services = None
    if getattr(args, "live_band", False):
        begin_host = time.perf_counter()
        solver, joint, context, drift_services = live_band.build(
            rows[:, :6],
            opts,
            out,
            r,
            ahead=ahead,
            measure_passive=getattr(args, "passive_tau", None) == "measure",
            shared=getattr(args, "shared_steps", False),
            response_optics=getattr(args, "response_optics", None),
            chemistry=getattr(args, "thermal_rodas", None),
        )
        begin_host += r["model_s"]
    else:
        solver, r["model_s"] = measured(
            lambda x: Endpoint(x, atomic_rates=args.atomic_rates), rows[:2, :6]
        )
        begin_host = time.perf_counter()
        joint, r["host"], context, projection = build(
            solver,
            rows[:, :6],
            opts,
            workers=args.host_workers,
            variant=args.endpoint_sky,
            response=args.angular_response,
        )
        if args.primary_spline:
            from .primary_spline import install

            context = install(args, r, solver.model.SS, context)
        r["projection"] = projection.options()
    r.update(
        host_setup_s=time.perf_counter() - begin_host,
        background_bytes_per_round=r["host"]["bytes"] * args.steps * r.get("chain_groups", 1),
    )
    snapshot(out, r)
    print("Model and host prepared", r["model_s"], r["host_setup_s"], r["host"], flush=True)
    (c, jac), r["initial_joint"] = timed(jax.jit(joint), (rows[:, :6], *context), 0)
    terms, gx, gc = make_force(score, lowe)(rows, c)
    grad = pullback(gx, gc, jac)
    # The derivative tensor is saved in groups of up to four initial points.
    for i in range(0, len(rows), 4):
        save(
            out,
            f"columns_{i:02d}",
            rows=rows[i : i + 4],
            c=c[i : i + 4],
            jac=jac[:, i : i + 4],
            parts=terms[i : i + 4],
            grad=grad[i : i + 4],
        )
    (root, r["curvature"]), r["metric_s"] = measured(
        limit_curvature, shift, base, c, jac, decode, score
    )
    after = None
    if args.foreground:
        from foreground import triangular_root
        from .conditional_step import for_stream

        root = np.asarray(triangular_root(root))
        after = for_stream(
            args,
            r,
            names,
            center,
            target,
            score,
            shift,
            encode,
            decode,
            refresh=make_force(score, lowe),
        )
    rotation = {}
    if getattr(args, "live_rotation", False):
        from .live_rotation import geometry
        from .paired import positions

        _, fixture, _ = positions(args.positions, len(names), 4)
        mean = encode(fixture.reshape(-1, len(names))[info["excluded"] :]).mean(axis=0)
        origin = geometry(root, shift, mean)
        rotation = dict(origin=origin, pilot_mean=mean)
        r.update(integrator="live_rotation", separate_foreground=True, origin_sha256=digest(origin))
    save(
        out, "metric", root=root, x=rows, scale=scale, shift=shift, pilot_root=base,
        eigen=eigen, **rotation,
    )
    r["metric_sha256"] = digest(root)
    snapshot(out, r)
    sample(
        args,
        r,
        solver.gpu,
        joint,
        context,
        shift,
        decode,
        score,
        lowe,
        root,
        (terms, grad),
        compile_call,
        after=after,
        ahead=ahead,
        pilot_rows=pilot_rows,
        drift_services=drift_services,
        rotation_origin=rotation.get("origin"),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("positions", type=Path)
    p.add_argument("--chains", type=int, choices=(2, 4, 8, 16, 32), default=8)
    p.add_argument(
        "--ode-precision",
        choices=("double", "single", "factors"),
        default="double",
        help="Precision for both trajectory and endpoint. Nondefault options are diagnostic targets.",
    )
    p.add_argument(
        "--live-band",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Solve the 164-mode mixed-precision equations and six columns at every drift",
    )
    p.add_argument(
        "--response-optics",
        choices=("packed", "sources"),
        help="Experimental live HMC projection with four transfer columns or five source fields",
    )
    p.add_argument(
        "--drift-queue",
        choices=("apply", "measure"),
        help="Overlap a grouped live background across consecutive Verlet drifts",
    )
    p.add_argument(
        "--shared-steps",
        action="store_true",
        help="Use the growth/phase cap for all four live sensitivities",
    )
    p.add_argument(
        "--passive-tau",
        choices=("apply", "measure"),
        help="Skip exactly homogeneous optical-depth responses in live physical groups",
    )
    p.add_argument("--wave-tiles", type=int, default=1)
    p.add_argument("--host-workers", type=int, choices=(1, 2, 4), default=1)
    p.add_argument("--atomic-rates", action="store_true")
    p.add_argument("--early-system", action="store_true", help="Use the reduced early hierarchy")
    p.add_argument("--angular-response", action="store_true")
    p.add_argument(
        "--merge-saves",
        action="store_true",
        help="Apply the moving-output derivative after combining the aligned intervals",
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
        "--foreground",
        type=int,
        default=0,
        help="Refresh foreground amplitudes and the starting force from retained FP64 columns",
    )
    p.add_argument(
        "--column-pullback",
        action="store_true",
        help="Contract six spectral columns explicitly before pulling back the coordinates",
    )
    p.add_argument(
        "--endpoint-sky",
        choices=FULL_SKIES,
        default="native",
        help="The same full-angle FP64 moving projection at every drift, including the endpoint.",
    )
    p.add_argument("--steps", type=int, default=3)
    p.add_argument("--dt", type=float, default=0.32)
    p.add_argument("--block", type=int, default=8)
    p.add_argument("--blocks", type=int, default=4)
    p.add_argument(
        "--resume-from",
        type=Path,
        help="Import a verified prefix from a previous out/stream directory",
    )
    p.add_argument("--warm", type=int, default=2)
    p.add_argument("--lowe-secant", action="store_true")
    p.add_argument("--seed", type=int, default=821379)
    from .endpoint_plan import check_frame, check_spline, rotation_option, spline_option

    spline_option(p)
    rotation_option(p)
    p.add_argument("--warm-frame", type=int, default=0, metavar="ROUNDS")
    args = p.parse_args()
    check_spline(p, args)
    check_frame(p, args)
    if args.live_rotation and not (
        args.column_pullback and args.foreground > 0 and args.steps == 1 and 0 < args.dt < np.pi
    ):
        p.error("Use one live rotation with a foreground update and an angle between zero and pi")
    if args.foreground_means and not args.multiple_try:
        p.error("Use --foreground-means with --multiple-try")
    if args.multiple_try and args.foreground <= 0:
        p.error("Use positive --foreground with --multiple-try")
    banded = getattr(args, "live_band", False)
    if args.response_optics and not banded:
        p.error("Use --response-optics only with --live-band")
    if (args.shared_steps or args.thermal_rodas) and not banded:
        p.error("Shared steps and hydrogen chemistry require live banded derivatives")
    if args.drift_queue and not (
        banded and args.chains > 8 and args.steps >= 2 and args.foreground
    ):
        p.error(
            "Use --drift-queue with grouped live HMC, foreground updates and two or more drifts"
        )
    if args.passive_tau and not banded:
        p.error("Use --live-band for the passive optical-depth direction")
    if args.chains > 8 and not banded:
        p.error("Use --live-band for groups of eight direct gradients")
    if banded:
        from . import live_band

        try:
            live_band.check(args)
        except ValueError as exc:
            p.error(str(exc))
    if args.foreground < 0 or (
        args.foreground
        and (not args.column_pullback or (args.ode_precision != "double" and not banded))
    ):
        p.error("Use --column-pullback and either double precision or the band-hmc preset")
    if (
        not np.isfinite(args.dt)
        or min(args.dt, args.steps, args.blocks, args.warm, args.block, args.wave_tiles) <= 0
    ):
        p.error("Require positive finite step and counts")
    if args.ode_precision != "double":
        print("Diagnostic precision also changes the numerical endpoint.", flush=True)
    run(args)
