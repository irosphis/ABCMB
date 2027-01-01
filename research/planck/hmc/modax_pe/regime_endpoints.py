"""Measure physical precision by perturbation regime on one GPU and fixed Planck rows."""

import argparse
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np

from . import pipeline
from .common_endpoints import FIDUCIAL, reference
from .endpoint_batch import checked_result, prepare_batch
from .evolution import solve
from .measure import digest, measured, save, snapshot
from .phase_precision import CONFIGS, PhasePrecision, balanced_order


def counters(stats, work):
    """Tie reported attempts to the four controlling phases, including skipped rows."""
    if work.shape != (*stats.shape[:-1], 4, 3) or np.any(work < 0):
        raise ValueError("Expected one set of counters per adaptive phase and mode")
    a, r = work[..., :2].sum(axis=-2).astype(np.int64).reshape(-1, 2).T
    np.testing.assert_array_equal(a + r, stats[..., 1].ravel())
    np.testing.assert_array_equal(r, stats[..., 2].ravel())
    return dict(
        trials=int((a + r).sum()),
        rejected=int(r.sum()),
        phase_trials=work[..., :2].sum((0, 1, 3)).tolist(),
        phase_rejected=work[..., 1].sum((0, 1)).tolist(),
    )


def run(args, finish):
    from projection import common_grid

    log, x, recorded, solver, k, opts, decode, cpu, prep, score = prepare_batch(
        args, refinement=False, phase_comparison=True
    )
    n = len(x[0])
    device = solver.gpu
    (chi, measure), log["fiducial_s"] = measured(reference, solver, cpu, prep, n)
    start = time.perf_counter()
    raw, (cache, optics, native), info = common_grid.build(
        solver.model.SS,
        solver.angular,
        chi,
        measure,
        method="combined",
        lens_width=2,
        radials=3,
        single_tables=True,
    )
    geometry = jax.block_until_ready((cache, optics, native))
    project = pipeline.projection(decode, raw, n)
    log["grid_s"] = time.perf_counter() - start
    launch, log["double_build"] = finish(n * len(k))
    readers = {name: PhasePrecision(launch, name) for name in CONFIGS}
    engines = {
        name: jax.jit(solve(k, n, opts, value_ffi=reader)) for name, reader in readers.items()
    }
    log.update(
        common=info,
        fiducial=FIDUCIAL,
        reference_sha256=digest((chi, measure)),
        precision_by_system={name: reader.record() for name, reader in readers.items()},
    )
    save(args.out, "reference", chi=chi, measure=measure, rows=np.asarray(FIDUCIAL))
    snapshot(args.out, log)
    print("Phase engines ready", log["double_build"]["wait_s"], flush=True)

    @jax.jit
    def sky(rows, h, t, bg, context):
        c, jac = project(h, t, bg, context)
        if jac is not None or c.dtype != jnp.float64:
            raise ValueError("Unexpected projection or output precision")
        return c, score(rows, c)

    def prepare(i):
        return cpu(x[i, :, :6])

    def consume(i, thermal):
        (physical, background), transfer = measured(prep, jax.device_put(thermal, device))
        rows = jax.device_put(x[i], device)
        timing = dict(order=balanced_order(i), transfer_s=transfer)
        for name in timing["order"]:
            (h, status, work), ode = measured(engines[name], *physical)
            if h.dtype != jnp.float64:
                raise ValueError("Lost FP64 outer state between regimes")
            (c, parts), sky_s = measured(sky, rows, h, physical[-1], background, geometry)
            if any(a.devices() != {device} for a in (c, parts, status)):
                raise RuntimeError("Physical results left the selected GPU")
            stats = np.asarray(status)
            result = dict(c=np.asarray(c), parts=np.asarray(parts), stats=stats)
            try:
                delta = checked_result(result, recorded[i])
            except (ArithmeticError, AssertionError):
                log["failure"] = dict(group=i, code=name, failed_modes=int(stats[..., 0].sum()))
                snapshot(args.out, log)
                raise
            timing[name] = dict(
                ode_s=ode,
                project_score_s=sky_s,
                component_max=delta,
                **counters(stats, np.asarray(work)),
            )
            save(args.out, f"{name}_{i:03d}", rows=x[i], recorded=recorded[i], **result)
            del h, status, work, c, parts
        timing["peak_bytes"] = device.memory_stats()["peak_bytes_in_use"]
        log["calls"][str(i)] = timing
        log["completed"] = i + 1
        snapshot(args.out, log)
        print(
            "Physical ODE",
            i + 1,
            len(x),
            [round(timing[k]["ode_s"], 4) for k in CONFIGS],
            flush=True,
        )
        return None, dict(transfer_s=transfer)

    _, log["queue"] = pipeline.stream(list(range(len(x))), prepare, consume, overlap=True)
    log["end"] = time.time()
    snapshot(args.out, log)


if __name__ == "__main__":
    from .double_launch import compiler

    parser = argparse.ArgumentParser(description=__doc__)
    for label in ("inputs", "data", "out", "nominal_overlay"):
        parser.add_argument(label, type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--primary-replay", action="store_true")
    mode.add_argument("--channel-products", action="store_true")
    mode.add_argument("--residual-replay", action="store_true")
    mode.add_argument("--compact-replay", action="store_true")
    mode.add_argument("--ray-replay", action="store_true")
    mode.add_argument("--controller-replay", action="store_true")
    mode.add_argument("--growth-replay", action="store_true")
    mode.add_argument("--thermal-replay", action="store_true")
    mode.add_argument("--mode-replay", action="store_const", const="weighted")
    parser.add_argument("--save-midpoint", action="store_true")
    parser.add_argument(
        "--binary-clock", action="store_true",
        help="Compare binary and original hydrogen controllers against Kvaerno3",
    )
    opts = parser.parse_args()
    if opts.save_midpoint and not opts.primary_replay:
        parser.error("The value-only DISCO comparison requires --primary-replay")
    if opts.binary_clock and not opts.thermal_replay:
        parser.error("The binary clock comparison requires --thermal-replay")
    if opts.thermal_replay:
        from . import thermal_sky

        thermal_sky.run(opts)
        raise SystemExit(0)
    if (
        opts.channel_products
        or opts.residual_replay
        or opts.compact_replay
        or opts.ray_replay
        or opts.controller_replay
        or opts.growth_replay
        or opts.mode_replay
    ):
        from . import primary_replay

        primary_replay.run(
            opts,
            None,
            products=opts.channel_products,
            residual=opts.residual_replay,
            compact=opts.compact_replay,
            rays=opts.ray_replay,
            controllers=opts.controller_replay or bool(opts.mode_replay) or opts.growth_replay,
        )
        raise SystemExit(0)
    if opts.primary_replay:
        from .primary_replay import run as experiment
    else:
        experiment = run
    with compiler(opts.nominal_overlay) as build:
        experiment(opts, build)
