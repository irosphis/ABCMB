"""Time short Planck trajectories with physical derivatives and exact SimAll decisions."""

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import jax
import jax.numpy as jnp
import modax
import numpy as np
from dynamics import coordinates, precondition
from endpoint import Endpoint
from projection.options import Projection
from research.planck.hmc.operator.device.options import Evolution
from score import make_force, pullback
from target import build_target

from .bridge import evaluator
from .direct_hmc import block, value_force
from .live import ModaxEndpoint
from .measure import begin, digest, inputs, measured, save, snapshot, timed
from .step_limit import describe


def compile_call(fn, args):
    """Separate tracing/lowering, compilation and actual execution."""
    jax.block_until_ready(args)
    t = time.perf_counter()
    lowered = jax.jit(fn).lower(*args)
    mid = time.perf_counter()
    compiled = lowered.compile()
    report = dict(lower_s=mid - t, compile_s=time.perf_counter() - mid)
    storage = compiled.memory_analysis()
    if storage is not None:
        report["xla_bytes"] = {
            k: int(getattr(storage, k))
            for k in (
                "argument_size_in_bytes",
                "output_size_in_bytes",
                "alias_size_in_bytes",
                "temp_size_in_bytes",
            )
        }
    return compiled, report


def run(args):
    out = args.out
    modax.set_precision("single" if args.interior == "single" else "double")
    report = begin(out, args.backend, ["blackjax", "modax-solvers", "numba-enzyme-cuda"])
    row_host = next(inputs())[1]
    target = json.loads((Path(__file__).parents[2] / "nuisance.json").read_text())
    names, center, scale, score, _ = build_target(args.data, target)
    lowe = None
    if args.lowe_secant:
        from lowe_force import LowEForce

        lowe = LowEForce.read(args.data, names)
    report["lowE_force"] = "one-bin secant" if args.lowe_secant else "omitted"
    report["endpoint_lowE"] = "SimAll table"
    force = make_force(score, lowe)
    encode, decode = coordinates(names, center, scale, target)
    # Per-chain translations are fixed, hence have unit Jacobian. At z=0
    # the two distinct starts reproduce the control rows without a matrix inverse.
    shift = jnp.asarray(encode(row_host))
    rows, ld, dx, dld = decode(shift)
    z = jnp.zeros_like(rows)
    np.testing.assert_allclose(rows, row_host, rtol=1.0e-12, atol=1.0e-12)
    report.update(
        names=names,
        center=center.tolist(),
        scales=scale.tolist(),
        components=["Plik", "Commander", "SimAll", "prior"],
        steps=args.steps,
        block=args.block,
        blocks=args.blocks,
        chains=len(z),
        dt=args.dt,
        seed=args.seed,
        ridge=args.ridge,
        independent_rows=not args.no_wrapper,
        clock="ABCMB",
        completed=0,
        series=[],
    )
    if args.backend == "cuda":
        options = Evolution("rodas5p", align_events=True, descending=True, register_factors=True)
        solver, setup = measured(Endpoint, rows[:, :6], 512, options)
    else:
        report["kernel"] = describe()
        if report["kernel"]["max_step"] != 0.03:
            raise ValueError("Use the capped modax comparison source")

        def make(x):
            return ModaxEndpoint(
                x,
                512,
                "compact",
                Projection(),
                max_directions_per_thread=args.width,
                drop_frozen=args.drop_frozen,
            )

        solver, setup = measured(make, rows[:, :6])
        options = solver.options
    report.update(options=asdict(options), setup_s=setup, projection=solver.projection.options())
    snapshot(out, report)

    def staged(x):
        c, jac, counters, times = solver.compute(x[:, :6], True)
        parts, gx, gc = force(x, c)
        return c, jac, counters, times, parts, pullback(gx, gc, jac)

    (c, jac, counters, times, parts, g), stage = timed(staged, (rows,), args.warm)
    report.update(staged=stage, staged_last_s=times.tolist(), staged_last_counts=counters.tolist())
    save(out, "baseline", x=rows, c=c, jac=jac, grad=g, parts=parts)
    print("Staged", args.backend, stage["median_s"], flush=True)
    snapshot(out, report)
    if args.metric:
        with np.load(args.metric, allow_pickle=False) as f:
            np.testing.assert_array_equal(f["x"], rows)
            np.testing.assert_array_equal(f["scale"], scale)
            np.testing.assert_array_equal(f["ridge"], args.ridge)
            root, eigen = f["root"], f["eigen"]
    else:
        metric_force = force if lowe is None else make_force(score)
        (root, eigen), elapsed = measured(
            lambda: precondition(shift, c, jac, decode, metric_force, pullback, ridge=args.ridge)
        )
        report["metric_s"] = elapsed
    save(out, "metric", root=root, x=rows, scale=scale, ridge=args.ridge, eigen=eigen, shift=shift)
    report["metric_sha256"] = digest(root)
    root = jnp.asarray(root)

    def physical(q):
        return decode(q + shift)

    joint, info = evaluator(solver, rows[:, :6])
    report["host"] = info
    # This is an aggregate of the transfer payload, not an estimate of
    # hardware bus utilization. The callback moves all leaves on each drift.
    report["background_bytes_per_round"] = info["bytes"] * args.steps
    context = (root, solver.table, solver.angular)
    fn = value_force(joint, score, physical, independent=not args.no_wrapper, lowe=lowe)
    start, build = compile_call(fn, (z, *context))
    (value, grad, actual, logdet, initial_x, initial_c), cost = timed(
        start, (z, *context), args.warm
    )
    wanted = (g * dx + dld) @ root
    report.update(
        force_build=build,
        force=cost,
        stage_to_force_components=np.asarray(actual - parts).tolist(),
        stage_to_force_abs=float(jnp.max(abs(grad - wanted))),
    )
    norm = jnp.linalg.norm(wanted, axis=1)
    report["stage_to_force_relative"] = (jnp.linalg.norm(grad - wanted, axis=1) / norm).tolist()
    np.testing.assert_allclose(initial_x, rows, rtol=1.0e-12, atol=1.0e-12)
    save(
        out,
        "initial",
        z=z,
        x=initial_x,
        c=initial_c,
        value=value,
        parts=actual,
        force=grad,
        ld=logdet,
        staged_force=wanted,
    )
    snapshot(out, report)
    np.testing.assert_allclose(logdet, ld, rtol=0, atol=1.0e-11)
    np.testing.assert_allclose(value, actual.sum(-1) + logdet, rtol=0, atol=1.0e-10)
    # The GPU integration can follow a different adaptive path after fusion.
    # Enforce a coarse failure threshold and retain the actual residuals.
    if float(jnp.max(abs(actual - parts))) > 0.02 or max(report["stage_to_force_relative"]) > 0.02:
        raise ArithmeticError("Investigate changed inputs or derivatives before sampling")
    print("Joint", args.backend, cost["median_s"], report["stage_to_force_relative"], flush=True)

    if args.compare_wrapper:
        other = value_force(joint, score, physical, independent=args.no_wrapper, lowe=lowe)
        alternate, preparation = compile_call(other, (z, *context))
        result, alternative = timed(alternate, (z, *context), args.warm)
        diff = [
            float(jnp.max(abs(a - b)))
            for a, b in zip(
                (value, grad, actual, logdet, initial_x, initial_c), result, strict=True
            )
        ]
        report["alternative"] = dict(
            independent_rows=args.no_wrapper,
            build=preparation,
            cost=alternative,
            max_abs=dict(zip(("value", "force", "parts", "ld", "rows", "cl"), diff, strict=True)),
        )
        snapshot(out, report)
        print("Other transform", args.backend, alternative["median_s"], diff, flush=True)
        del alternate, result
    del start
    state = (jax.random.PRNGKey(args.seed), z, value, grad, actual)
    dt = jnp.asarray(args.dt, dtype=z.dtype)
    interior = None
    if args.interior:
        from .interior import configure

        fn, interior, context = configure(
            solver,
            rows,
            physical,
            score,
            args,
            report,
            fn,
            context,
            z,
            (value, grad, actual, logdet, initial_x, initial_c),
            compile_call,
            lowe,
        )
        snapshot(out, report)
    scan = block(fn, steps=args.steps, count=args.block, interior=interior)
    if args.round_trip:
        from .roundtrip import instrument

        scan, disabled = instrument(scan, state, args.block)
        context = (*context, disabled)
    runner, report["scan_build"] = compile_call(scan, (state, dt, *context))
    snapshot(out, report)
    for i in range(args.blocks):
        before = state
        (state, trace), series = timed(runner, (state, dt, *context), 0)
        if any(a.devices() != {solver.gpu} for a in jax.tree.leaves(trace)):
            raise RuntimeError("The trajectory must return on GPU")
        x = physical(trace["z"] @ root.T)[0]
        # Save atomically after checking every substep. An invalid solve
        # invalidates the entire block, even if it would have been rejected.
        save(out, f"block_{i:04d}", x=x, **trace)
        save(
            out,
            "checkpoint",
            key=state[0],
            z=state[1],
            value=state[2],
            force=state[3],
            parts=state[4],
            block=i,
        )
        series["accept"] = int(np.asarray(trace["accepted"]).sum())
        series["max_abs_delta"] = float(jnp.max(abs(trace["delta"])))
        report["series"].append(series)
        report["completed"] += args.block
        print(
            "Direct HMC",
            args.backend,
            report["completed"],
            series["first_s"],
            series["accept"],
            flush=True,
        )
        snapshot(out, report)
    report["end"] = time.time()
    snapshot(out, report)
    if args.round_trip:
        from .roundtrip import audit

        report["reverse"] = audit(out, runner, before, dt, context, trace)
        snapshot(out, report)
    if args.interior:
        from .interior import verify

        del runner
        report["fp64_replay"] = verify(out, report, staged, physical, root)
        snapshot(out, report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("backend", choices=["cuda", "modax"])
    p.add_argument("out", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("--metric", type=Path)
    p.add_argument("--seed", type=int, default=270319)
    p.add_argument("--dt", type=float, default=0.2)
    p.add_argument("--ridge", type=float, default=0.05)
    p.add_argument("--width", type=int, choices=[1, 2, 4], default=4)
    p.add_argument("--drop-frozen", action="store_true")
    p.add_argument("--no-wrapper", action="store_true")
    p.add_argument(
        "--lowe-secant",
        action="store_true",
        help="Add the one-bin SimAll secant to proposal forces only",
    )
    p.add_argument("--interior", choices=("single", "factors", "double"))
    p.add_argument(
        "--round-trip",
        action="store_true",
        help="Reverse the final block's raw endpoints with fresh direct solutions after sampling",
    )
    p.add_argument("--compare-wrapper", action="store_true")
    p.add_argument("--warm", type=int, default=2)
    p.add_argument("--steps", type=int, default=2)
    p.add_argument("--blocks", type=int, default=4)
    p.add_argument("--block", type=int, default=2)
    cfg = p.parse_args()
    if min(cfg.dt, cfg.ridge, cfg.steps, cfg.blocks, cfg.block, cfg.warm) <= 0:
        p.error("Use positive scales and counts")
    if cfg.backend == "cuda" and (cfg.width != 4 or cfg.drop_frozen):
        p.error("Width and compression are specific to the modax comparison")
    if cfg.interior and (cfg.backend != "cuda" or cfg.steps < 2):
        p.error("Use CUDA endpoints and two or more drifts with an interior control")
    run(cfg)
