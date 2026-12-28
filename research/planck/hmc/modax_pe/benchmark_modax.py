"""Measure ABCMB on modax in a separate Enzyme environment."""

import argparse
import time
from dataclasses import asdict, replace
from pathlib import Path

import jax
import jax.numpy as jnp
import modax
import numpy as np

from .evolution import Options, solve
from .measure import FIELDS, begin, digest, inputs, record, snapshot, timed
from .reader import gpu_resources
from .sensitivity import physical_solution
from .step_limit import describe


def column_test(kernel, physical, rows, reference, warm):
    """Test a scalar reverse pass at the exact expansion point of the input JVP.

    The statistic uses the full history and has a closed form pullback.
    The supplied coefficients and four actual derivatives are evaluated
    only at their stored input rows. Finite differences elsewhere always
    recompute the physical inputs, separately from this test.
    """
    point = jnp.asarray(rows[:, :4])

    def objective(x, fixed, columns):
        # Keep the physical history dynamic, out of the XLA executable.
        def encode(parameters):
            def value(a):
                delta = jnp.einsum("db...,bd->b...", a[1:], parameters - fixed)
                return a[0] + delta

            return tuple(value(a) for a in columns)

        fn = physical_solution(encode, lambda *v: kernel(*v)[0], single_width=4)
        y = fn(x)
        return jnp.mean(jnp.log1p(y * y), axis=(1, 2, 3)).sum()

    derivative = jax.jit(jax.value_and_grad(objective))
    (value, grad), report = timed(derivative, (point, point, physical), warm)
    y = reference[0]
    expected = jnp.mean(2.0 * y[None] * reference[1:] / (1.0 + y[None] ** 2), axis=(2, 3, 4)).T
    value0 = jnp.mean(jnp.log1p(y * y), axis=(1, 2, 3)).sum()
    report.update(
        value=float(value),
        direct_value=float(value0),
        grad=np.asarray(grad).tolist(),
        direct_grad=np.asarray(expected).tolist(),
        max_abs=float(jnp.max(jnp.abs(grad - expected))),
    )
    np.testing.assert_allclose(value, value0, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(grad, expected, rtol=1.0e-7, atol=1.0e-8)
    if not np.isfinite(np.asarray(grad)).all():
        raise ArithmeticError("Nonfinite reverse derivative")
    return report


def load(cache, label, rows):
    with np.load(cache / "packed" / (label + ".npz")) as f:
        np.testing.assert_array_equal(rows, f["rows"])
        waves = f["k"]
        data = tuple(f[n] for n in FIELDS)
    return waves, jax.block_until_ready(jax.device_put(data))


def run(args):
    if modax.target != "cuda":
        raise ValueError("CUDA modax expected")
    modax.set_precision(args.precision)
    out = args.out
    report = begin(
        out, args.name, ["modax-solvers", "numba-enzyme-cuda", "numba-cuda-mlir", "numba"]
    )
    options = Options(
        fused=not args.loop,
        stage_loop=args.loop,
        tighten=args.tighten,
        lu="fp32" if args.single_factors or args.precision == "single" else "fp64",
        max_steps=args.max_steps,
        aligned=not args.pointwise,
        compact=args.compact,
        drop_frozen=args.drop_frozen,
        split_quotients=args.split_quotients,
        max_directions_per_thread=args.max_directions_per_thread,
    )
    report.update(precision=modax.precision, options=asdict(options), kernel=describe())
    if report["kernel"]["max_step"] != args.expect_ceiling:
        raise ValueError("Select the matching modax source tree for the requested step limit")
    dispatch = None
    for label, rows, dual in inputs(not args.no_fd):
        if dual and (args.pointwise or args.primal_only):
            break
        waves, data = load(args.cache, label, rows)
        if dispatch is None:
            report["wave_sha256"] = digest(waves)
            kernel = solve(waves, 2, options)
            dispatch = jax.jit(kernel)
        elif digest(waves) != report["wave_sha256"]:
            raise ArithmeticError("Wave grid changed between inputs")
        n = 0 if label.startswith("fd_") else args.warm
        (h, status, work), clock = timed(dispatch, data, n)
        record(out, args.cache, report, label, h, status, {"evolution": clock}, work=work)
        if label in ("value", "dual"):
            try:
                info = gpu_resources(options, 4 if dual else 0, 2 * len(waves))
                if options.drop_frozen:
                    info["late"] = [
                        gpu_resources(options, 4 if dual else 0, 2 * len(waves), phase)
                        for phase in (2, 3)
                    ]
            except (OSError, RuntimeError) as exc:
                info = {"query_error": str(exc)}
            report["calls"][label]["launch"] = info
            print("Resource usage", label, info, flush=True)
            snapshot(out, report)
        if dual and args.check_motion:
            for key in ("move_boundaries", "move_saves"):
                control = replace(options, **{key: False})
                other = jax.jit(solve(waves, 2, control))
                (test, info, _), cost = timed(other, data)
                if np.any(np.asarray(info)[..., 0]):
                    raise ArithmeticError("Failed trajectory in a motion control")
                d = np.asarray(jnp.linalg.norm((h[1:] - test[1:]).reshape(4, -1), axis=1))
                scale = np.asarray(jnp.linalg.norm(h[1:].reshape(4, -1), axis=1))
                report[key] = {
                    "timing": cost,
                    "relative_l2": (d / np.maximum(scale, 1.0e-30)).tolist(),
                    "value_max_abs": float(jnp.max(jnp.abs(h[0] - test[0]))),
                }
                snapshot(out, report)
                del test
        if dual and args.reverse:
            print("Tracing the physical reverse pass", flush=True)
            report["reverse"] = column_test(kernel, data, rows, h, args.warm)
            snapshot(out, report)
            print("Reverse", report["reverse"], flush=True)
        del h, status, data
    report.update(end=time.time())
    snapshot(out, report)
    if args.scale_time:
        from .scaling import sweep

        def bind(dual, count):
            return jax.jit(solve(waves, count, options))

        def serialized(count):
            return jax.jit(solve(waves, count, replace(options, scan_phases=True)))

        sweep(
            out,
            args.cache,
            report,
            waves,
            bind,
            deadline=report["start"] + args.scale_time,
            phase_scan=serialized if args.scan_large else None,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("--name", default="modax")
    p.add_argument("--split-quotients", action="store_true")
    p.add_argument("--single-factors", action="store_true")
    p.add_argument("--precision", choices=("single", "double"), default="double")
    p.add_argument("--compact", action="store_true")
    p.add_argument("--drop-frozen", action="store_true")
    p.add_argument("--max-directions-per-thread", type=int)
    p.add_argument("--loop", action="store_true")
    p.add_argument("--expect-ceiling", type=float, choices=[0.03, 0.015, 0.0075])
    p.add_argument("--pointwise", action="store_true")
    p.add_argument("--primal-only", action="store_true")
    p.add_argument("--no-fd", action="store_true")
    p.add_argument("--check-motion", action="store_true")
    p.add_argument("--scale-time", type=float, default=0.0)
    p.add_argument("--scan-large", action="store_true", help="Bound phase scratch at 8 dual rows")
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--max-steps", type=int, default=2048)
    p.add_argument("--tighten", type=float, default=1.0)
    p.add_argument("--warm", type=int, default=3)
    run(p.parse_args())
