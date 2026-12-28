"""Run a directly differentiated, multi-chain Planck benchmark on one CUDA device."""

import argparse
import json
import time
from pathlib import Path

import blackjax
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from boltzmann import host_background, prepare, stages
from dynamics import (
    coordinates,
    integrator,
    precondition,
    rw_accept,
    rw_propose,
    transition,
)
from research.planck.hmc.operator.device.options import Evolution
from score import make_force, pullback

from target import build_target


def compare_positions(source, report, x0, evaluate, save):
    """Replay the same physical substeps, regrouping pairs for larger batches."""
    meta = json.loads((source / "summary.json").read_text())
    for key in ("names", "scale", "center", "device", "jax", "blackjax"):
        if meta[key] != report[key]:
            raise ValueError(f"Input mismatch in {key}")
    with np.load(source / "seed.npz") as seed:
        np.testing.assert_allclose(x0[::(len(x0) - 1)], seed["x"], rtol=0, atol=1e-12)
    substeps = []
    for i, move in enumerate(meta["moves"]):
        if move["label"] != "hmc" or move["i"] != i:
            raise ValueError("The source must contain consecutive HMC moves")
        with np.load(source / f"hmc_{i}.npz") as arrays:
            substeps.extend(arrays[f"x_step{k}"] for k in range(meta["L"]))
    batch = len(x0)
    if batch == 2:
        groups = [(f"matched_{i // meta['L']}_{i % meta['L']}", x)
                  for i, x in enumerate(substeps)]
    else:
        points = np.concatenate(substeps)
        if len(points) % batch:
            raise ValueError("Expected enough complete batches of control positions")
        groups = [(f"batch_{i}", x) for i, x in enumerate(points.reshape(-1, batch, x0.shape[-1]))]
    for name, rows in groups:
        x = jax.device_put(rows, jax.devices()[0])
        c, jac, parts, g = evaluate(x, "matched")
        save(name, x=x, c=c, jac=jac, parts=parts, force=g)
    print("Completed matched gradient evaluations", flush=True)


def run(args):
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    if (out / "summary.json").exists():
        raise FileExistsError("Choose a fresh output directory")
    dev = jax.devices()[0]
    assert dev.platform == "gpu" and jax.config.x64_enabled
    indexed_saves = args.indexed_saves or args.paired_saves
    report = dict(
        device=dev.device_kind,
        jax=jax.__version__,
        blackjax=blackjax.__version__,
        dt=args.dt,
        L=args.steps,
        rw_scale=args.rw_scale,
        seed=20261213,
        secant_lowe=args.secant_lowe,
        metric_ridge=args.metric_ridge,
        paired_implicit=args.paired_implicit,
        paired_saves=args.paired_saves,
        chains=args.chains,
        grid=args.grid,
        node_design=args.node_design,
        compact_history=args.compact_history,
        host_background=args.host_background,
        map_recombination=args.map_recombination,
        linear_precision=args.linear_precision,
        interior_table=args.interior_table,
        paired_interior=args.paired_interior,
        endpoint_projection="cuda_native" if args.cuda_projection else "native",
        angular_cache=args.angular_cache,
        row_major=args.row_major,
        indexed_saves=indexed_saves,
        implicit_jvp=args.implicit_mode or args.paired_implicit or indexed_saves,
        events=[],
        moves=[],
    )

    def write():
        p = out / "summary.part"
        p.write_text(json.dumps(report, allow_nan=False, indent=2))
        p.replace(out / "summary.json")

    def save(name, **items):
        tmp = out / (name + ".part")
        items = jax.device_get(items)
        assert all(np.isfinite(a).all() for a in items.values()), name
        with tmp.open("wb") as f:
            np.savez(f, **items)
        tmp.replace(out / (name + ".npz"))

    compilations = []

    def observer(event, duration, **kw):
        if event == "/jax/core/compile/backend_compile_duration":
            compilations.append(float(duration))

    jax.monitoring.register_event_duration_secs_listener(observer)

    def clock(label, fn, *inputs):
        jax.block_until_ready(inputs)
        compilations.clear()
        start = time.perf_counter()
        result = jax.block_until_ready(fn(*inputs))
        took = time.perf_counter() - start
        if label != "prepare":
            assert all(
                a.devices() == {dev} for a in jax.tree.leaves(result) if isinstance(a, jax.Array)
            )
        stats = dev.memory_stats() or {}
        report["events"].append(
            dict(
                phase=label,
                seconds=took,
                wall=time.time(),
                xla_s=sum(compilations),
                peak_bytes=stats.get("peak_bytes_in_use"),
                bytes=stats.get("bytes_in_use"),
            )
        )
        print(
            label,
            round(took, 4),
            "XLA",
            round(sum(compilations), 3),
            "peak",
            stats.get("peak_bytes_in_use"),
            flush=True,
        )
        write()
        return result

    spec = json.loads(Path(__file__).resolve().parents[1].joinpath("nuisance.json").read_text())
    names, center, scale, score, _ = build_target(args.data, spec)
    assert len(names) == 27
    report.update(names=names, scale=scale.tolist(), center=center.tolist())
    lowe = None
    if args.secant_lowe:
        from lowe_force import LowEForce
        lowe = LowEForce.read(args.data, names)
    force = make_force(score, lowe)
    # Keep secants out of the finite differences used for smooth curvature.
    smooth_force = force if lowe is None else make_force(score)
    encode, decode = coordinates(names, center, scale, spec)
    init = np.tile(center, (args.chains, 1))
    init[:, :6] += np.linspace(-0.45, 0.45, args.chains)[:, None] * scale[:6]
    q0 = jax.device_put(encode(init), dev)
    x0, ld0, dx0, dld0 = decode(q0)
    np.testing.assert_allclose(x0, init, atol=1e-12, rtol=1e-13)
    model = clock(
        "prepare", prepare, x0[::(args.chains - 1), :6], False, report["implicit_jvp"], report["indexed_saves"],
        args.grid, args.row_major, args.node_design, args.compact_history, args.linear_precision,
    )
    report.update(modes=len(model.PE.k_axis_perturbations), cmb_modes=model.SS.n_k_cmb,
                  transfer_modes=len(model.SS.k_axis_transfer))
    columns, _ = model.PE._table_layout()
    width = 1 + sum(s.num_equations for s in model.PE.species_list)
    report.update(state_width=width, saved_width=width if columns is None else len(columns),
                  output_times=model.PE.specs["n_lna_PE"])
    print("Saved components", report["saved_width"], "of", width, flush=True)
    print("Grid", args.grid, report["modes"], "modes, row major", args.row_major)
    print("Perturbation implicit_jvp", model.PE.specs.get("implicit_jvp", False), flush=True)
    _, (background, evolve, project) = stages(model, map_recombination=args.map_recombination)
    if args.host_background:
        print("Computing background and its tangents on CPU", flush=True)
        background = host_background(background, dev)

    if args.cuda_evolution:
        from research.planck.hmc.operator.device.coefficients import Grid
        from research.planck.hmc.operator.device.stages import cuda_evolution
        report.update(evolution_backend="cuda_scalar", background_rate=args.background_rate,
                      warp_evolution=args.warp_evolution, evolution=args.evolution.options(),
                      endpoint_solver="cuda_scalar", solver_stats=[])
        evolve = clock("cuda_binding", cuda_evolution, model.PE, Grid(args.background_rate),
                       4, args.warp_evolution, args.evolution)

    angular = None
    if args.angular_cache:
        from projection.angular import geometry
        angular = clock("angular_build", geometry, model.SS)
        report["angular_table_MiB"] = sum(a.nbytes for a in angular) / 2**20

    if args.cuda_projection:
        from projection.radial import projector as moving_projector, radial_data
        moving_grid = clock("moving_grid", radial_data, model.SS)
        fused = clock("moving_binding", moving_projector, model.SS, True)
        report["moving_table_MiB"] = sum(a.nbytes for a in moving_grid)/2**20

    grid = None
    if args.interior_table:
        from projection.lensed import projector, table_bytes
        report["radial_parts"] = 6 if args.interior_table == "float64" else 1
        build_grid, cached = projector(model.SS, parts=report["radial_parts"])

    def compute(rows, diff, tag, *, interior=False):
        nonlocal grid
        z, dz, dp = clock(tag + "_bg", background, rows, diff)
        result = clock(tag + "_pe", evolve, z, dz)
        if args.cuda_evolution:
            pt, dpt, stats = result
            info = np.asarray(stats)
            if np.any(info[..., 0]) or np.any(info[..., 3] != report["output_times"]):
                errors = info[info[..., 0] != 0][:10].tolist()
                raise ArithmeticError(f"CUDA evolution failed in {tag} with status {errors}")
            report["solver_stats"].append(dict(
                label=tag, trials=int(info[..., 1].sum()), rejected=int(info[..., 2].sum()),
                max_trials=int(info[..., 1].max())))
        else:
            pt, dpt = result
        if args.interior_table and tag == "init_g":
            # Freeze the reference before drawing any momentum. Warm the
            # approximate force on the same perturbations as the native seed.
            grid = clock("radial_build", build_grid, z, pt, getattr(jnp, args.interior_table))
            report["radial_table_MiB"] = table_bytes(grid) / 2**20
            warm = clock("radial_first", cached, grid, z, dz, dp, pt, dpt, angular)
            if not all(bool(jnp.isfinite(a).all()) for a in warm):
                raise FloatingPointError("Non-finite cached projection at the seeds")
            del warm
        if interior:
            if grid is None:
                raise RuntimeError("Missing fixed table for an interior force")
            return clock(tag + "_cls", cached, grid, z, dz, dp, pt, dpt, angular)
        if args.cuda_projection:
            return clock(tag + "_cls", fused, moving_grid, z, dz, dp, pt, dpt, angular)
        return clock(tag + "_cls", project, z, dz, dp, pt, dpt, angular)

    def gradients(x, tag, *, interior=False):
        c, jac = compute(x[:, :6], True, tag, interior=interior)
        assert c.shape == (len(x), 4, 2509) and jac.shape == (6, len(x), 4, 2509)
        components, gx, gc = clock(tag + "_score", force, x, c)
        g = clock(tag + "_pullback", pullback, gx, gc, jac)
        return c, jac, components, g

    c0, jac0, parts0, g0 = gradients(x0, "init_g")
    save("seed", x=x0, q=q0, c=c0, jac=jac0, parts=parts0, force=g0, ld=ld0, dx=dx0, dld=dld0)
    print("physical gradients in proposal units", np.asarray(g0 * scale)[:, :6], flush=True)
    if args.match_only:
        compare_positions(args.positions_from, report, x0, gradients, save)
        return
    root, eigs = clock("metric", lambda: precondition(
        q0, c0, jac0, decode, smooth_force, pullback, lowe=lowe, ridge=args.metric_ridge))
    z0 = jax.device_put(np.linalg.solve(root, np.asarray(q0).T).T, dev)
    root = jax.device_put(root, dev)
    save("metric", root=root, eigs=eigs, z=z0)

    @jax.jit
    def unpack(z):
        return decode(z @ root.T)

    @jax.jit
    def to_state(parts, ld, g, dx, dld):
        return parts.sum(-1) + ld, (g * dx + dld) @ root

    logp0, grad0 = to_state(parts0, ld0, g0, dx0, dld0)
    save("start", z=z0, x=x0, logp=logp0, grad=grad0)
    cache = []

    def value_force(z, *, interior=False):
        x, ld, dx, dld = unpack(z)
        c, j, parts, g = gradients(x, "interior" if interior else "g", interior=interior)
        cache.append((x, c, j, parts, g, ld))
        return to_state(parts, ld, g, dx, dld)

    verlet = integrator(value_force)
    interior_verlet = None
    if args.interior_table:
        interior_verlet = integrator(lambda z: value_force(z, interior=True))
    key = jax.random.PRNGKey(report["seed"])
    state = (z0, logp0, grad0)

    def record(label, i, elapsed, state, key, info, extra):
        x = unpack(state[0])[0]
        save(f"{label}_{i}", z=state[0], x=x, logp=state[1], key=key, **info, **extra)
        row = dict(
            label=label,
            i=i,
            seconds=elapsed,
            wall=time.time(),
            accept=info["accept"].tolist(),
            prob=info["prob"].tolist(),
            delta=info["delta"].tolist(),
        )
        report["moves"].append(row)
        write()
        print("move", label, i, round(elapsed, 2), row["accept"], row["prob"], flush=True)

    def hmc_move(i, label="hmc"):
        nonlocal key, state
        cache.clear()
        interior = None if label == "native" else interior_verlet
        t = time.perf_counter()
        state, key, info = jax.block_until_ready(
            transition(verlet, state, key, args.dt, args.steps, interior_step=interior)
        )
        elapsed = time.perf_counter() - t
        extra = dict(grad=state[2])
        for k, values in enumerate(cache):
            for name, a in zip(("x", "c", "jac", "parts", "force", "ld"), values):
                extra[f"{name}_step{k}"] = a
        if len(cache) != args.steps:
            raise RuntimeError("The number of evaluated forces changed")
        record(label, i, elapsed, state, key, info, extra)

    if args.paired_interior:
        # Matched random draws and metric, separate states. Alternate the
        # execution order to reduce the effect of device clock drift.
        controls = {name: (key, state) for name in ("native", "hmc")}
        for i in range(args.rounds):
            order = ("native", "hmc") if i % 2 == 0 else ("hmc", "native")
            for label in order:
                key, state = controls[label]
                hmc_move(i, label)
                controls[label] = (key, state)
        return

    hmc_move(0)
    if report["implicit_jvp"]:
        # Keep real HMC timings separate from the matched-input comparison.
        for i in range(1, args.rounds):
            hmc_move(i)
        def compare(x, label, name):
            c, jac, parts, g = gradients(x, label)
            save(name, x=x, c=c, jac=jac, parts=parts, force=g)

        if args.paired_implicit or args.paired_saves:
            key_to_disable = "indexed_saves" if args.paired_saves else "implicit_jvp"
            specs = {**model.PE.specs, key_to_disable: False}
            reference = eqx.tree_at(lambda m: m.PE.specs, model, specs)
            _, (_, evolve, _) = stages(reference)
            compare(x0, "init_reference", "reference_seed")
            source, label = out, "reference"
        elif args.positions_from:
            compare_positions(args.positions_from, report, x0, gradients, save)
            return
        else:
            print("Completed implicit HMC", flush=True)
            return

        meta = json.loads((source / "summary.json").read_text())
        assert meta["names"] == names and meta["scale"] == scale.tolist()
        for i, move in enumerate(meta["moves"]):
            assert move["label"] == "hmc" and move["i"] == i
            with np.load(source / f"hmc_{i}.npz") as arrays:
                for k in range(meta["L"]):
                    x = jax.device_put(arrays[f"x_step{k}"], dev)
                    compare(x, label, f"{label}_{i}_{k}")
        print("Completed matched gradient evaluations", flush=True)
        return

    def value(z):
        x, ld, _, _ = unpack(z)
        cube, _ = compute(x[:, :6], False, "f")
        parts = clock("f_score", score, x, cube)
        return parts.sum(-1) + ld, dict(trial_x=x, cube=cube, parts=parts, ld=ld)

    cf, _ = compute(x0[:, :6], False, "init_f")
    pf = clock("init_f_score", score, x0, cf)
    save("forward", x=x0, c=cf, parts=pf, ld=ld0)
    rw_z = z0
    rw_p = pf.sum(-1) + ld0
    rkey = jax.random.PRNGKey(report["seed"] + 1)

    def rw_move(i):
        nonlocal rw_z, rw_p, rkey
        t = time.perf_counter()
        rkey, keys, trial = rw_propose(rkey, rw_z, args.rw_scale)
        v, extra = value(trial)
        rw_z, rw_p, info = jax.block_until_ready(rw_accept(rw_z, rw_p, trial, v, keys))
        record("rw", i, time.perf_counter() - t, (rw_z, rw_p), rkey, info, extra)

    rw_move(0)
    for i in range(1, args.rounds):
        hmc_move(i)
        rw_move(i)
    # Full theory central differences at the first fixed reference point.
    # Each +/- pair is evaluated as an independent batch of two.
    for i in range(args.fd):
        step = [1.0e-5, 5.0e-5, 2.5e-4, 2.0e-4, 4.0e-4, 1.0e-4][i]
        xs = jnp.repeat(x0[:1], 2, axis=0).at[:, i].add(jnp.array([step, -step]))
        cc, _ = compute(xs[:, :6], False, "fd")
        pp = clock("fd_score", score, xs, cc)
        save(f"fd_{i}", step=np.array(step), x=xs, c=cc, parts=pp)
        print(
            "check", names[i], np.asarray((pp[0] - pp[1]) / (2 * step)), float(g0[0, i]), flush=True
        )
    for i in range(args.rounds, args.rw_rounds):
        rw_move(i)
    print("Completed", len(report["moves"]), "moves", flush=True)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("forces"))
    p.add_argument("--chains", choices=(2, 4, 8), type=int, default=2)
    p.add_argument("--match-only", action="store_true",
                   help="Warm up on the seed, then evaluate saved positions without making proposals")
    p.add_argument("--grid", choices=("dense", "sparse"), default="dense")
    p.add_argument("--linear-precision", choices=("fp64", "mixed", "fp32"), default="fp64",
                   help="Schur linear solves only. Mixed uses FP32 tails with an FP64 core.")
    p.add_argument("--host-background", action="store_true",
                   help="Run the background and its JVPs on CPU, including transfers in the timing")
    p.add_argument("--map-recombination", action="store_true",
                   help="Keep HyRex adaptive control flow scalar across independent histories")
    p.add_argument("--warp-evolution", action="store_true",
                   help="Solve each tridiagonal hierarchy inside one warp with sparse feedback")
    p.add_argument("--cuda-projection", action="store_true",
                   help="Fuse the moving native transfer integral and its JVP in CUDA")
    p.add_argument("--angular-cache", action="store_true",
                   help="Cache FP64 Wigner functions while retaining all lensing angles and multipoles")
    p.add_argument("--cuda-evolution", action="store_true",
                   help="Experimental FP64 ABCMB scalar CUDA integrator for both forces and endpoints")
    p.add_argument("--background-rate", type=int, default=512,
                   help="Number of shared CUDA background knots per unit of log scale factor")
    p.add_argument("--compact-history", action="store_true",
                   help="Save only the scalar moments needed by the perturbation table")
    p.add_argument("--node-design", help="Named design or ksets JSON for --grid sparse")
    p.add_argument("--row-major", action="store_true", help="Constrain the perturbation output layout")
    paired = p.add_mutually_exclusive_group()
    paired.add_argument(
        "--indexed-saves",
        action="store_true",
        help="Use implicit HMC with indexed saves only, skipping the paired reference solves",
    )
    paired.add_argument(
        "--paired-saves",
        action="store_true",
        help="Compare indexed and standard saves with the same implicit JVP at matched positions",
    )
    paired.add_argument(
        "--paired-implicit",
        action="store_true",
        help="Run implicit HMC and replay the same positions with iteration JVPs instead of RW/FD",
    )
    p.add_argument(
        "--implicit-mode",
        choices=("banded", "packed", "joint", "cyclic", "shared", "colored"),
        help="Select an experimental implicit JVP. Add --paired-implicit for matched reference solves.",
    )
    p.add_argument(
        "--positions-from",
        type=Path,
        help="After HMC, evaluate the recorded substeps of a previous paired run",
    )
    p.add_argument(
        "--interior-table", choices=("float32", "float64"),
        help="Use a frozen radial table only for intermediate HMC forces. Keep native endpoints.",
    )
    p.add_argument(
        "--paired-interior", action="store_true",
        help="Alternate cached HMC and native controls with matched random draws",
    )
    p.add_argument("--secant-lowe", action="store_true",
                   help="Use one-bin lowE secants only as a proposal force with exact raw MH")
    p.add_argument("--metric-ridge", type=float, default=.35,
                   help="Diagonal regularization in the proposal metric, independent of the prior")
    p.add_argument("--rounds", type=int, default=4)
    p.add_argument("--rw-rounds", type=int, default=8)
    p.add_argument("--fd", type=int, default=6)
    p.add_argument("--steps", type=int, default=2)
    p.add_argument("--dt", type=float, default=0.65)
    p.add_argument("--rw-scale", type=float, default=0.46)
    Evolution.arguments(p)
    a = p.parse_args(argv)
    a.evolution = Evolution.parse(a, p)
    if not np.isfinite(a.metric_ridge) or a.metric_ridge <= 0:
        p.error("--metric-ridge must be finite and positive")
    if a.node_design is not None and a.grid != "sparse":
        p.error("--node-design requires --grid sparse")
    if a.cuda_projection and (not a.angular_cache or not a.implicit_mode or a.paired_saves
                              or a.paired_implicit):
        p.error("--cuda-projection requires --angular-cache and an unpaired --implicit-mode")
    if a.warp_evolution and not a.cuda_evolution:
        p.error("--warp-evolution requires --cuda-evolution")
    if a.cuda_evolution and (a.implicit_mode != "shared" or a.paired_saves or a.paired_implicit
                             or a.linear_precision != "fp64"):
        p.error("--cuda-evolution requires unpaired --implicit-mode shared and FP64")
    standalone = a.implicit_mode or a.indexed_saves
    if a.paired_interior and (not a.interior_table or a.positions_from):
        p.error("--paired-interior requires --interior-table without --positions-from")
    if a.interior_table and (a.steps < 2 or a.match_only or a.paired_implicit or a.paired_saves
                             or not standalone or a.grid != "sparse" or a.node_design):
        p.error("--interior-table needs unpaired sparse HMC with at least two integration steps")
    if a.match_only and not a.positions_from:
        p.error("--match-only needs --positions-from")
    if a.chains != 2 and (not standalone or a.paired_saves or a.paired_implicit):
        p.error("Larger batches require unpaired implicit HMC or matched evaluations")
    if a.positions_from and (a.paired_implicit or a.paired_saves or not standalone):
        p.error("--positions-from requires an unpaired --implicit-mode or --indexed-saves run")
    if not (
        1 <= a.rounds
        and (a.paired_implicit or a.paired_saves or standalone or a.rounds <= a.rw_rounds)
        and 0 <= a.fd <= 6
        and a.steps > 0
        and a.dt > 0
        and a.rw_scale > 0
    ):
        p.error("Invalid experiment parameters")
    return a


if __name__ == "__main__":
    run(parse_args())
