"""Full FP64 Planck scores with one wide perturbation solve per phase.

The inputs are physical positions. Backgrounds and projection use
pairs. All modes and cosmologies enter the same perturbation call.
Times include synchronization at all stage boundaries.
"""

import argparse
import json
import os
import time
from dataclasses import asdict
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from .measure import begin, digest, measured, save, snapshot
from .paired import positions


def concatenate(parts):
    """Physical buffers use (direction, cosmology, ...)."""
    return tuple(jnp.concatenate(group, 1) for group in zip(*parts, strict=True))


def join(parts):
    """The Jacobian alone carries a leading direction index."""
    return {k: jnp.concatenate([p[k] for p in parts], 1 if k == "jac" else 0) for k in parts[0]}


def archive(folder, tag, values):
    """Split files only after measurement to keep each saved block below 3 MiB."""
    if len(values["rows"]) % 4:
        raise ValueError("Expected full four-row storage blocks")
    for i in range(0, len(values["rows"]), 4):
        block = {k: v[:, i : i + 4] if k == "jac" else v[i : i + 4] for k, v in values.items()}
        save(folder, f"{tag}_{i:02d}", **block)


def instrument(fn, profile):
    """Measure the static storage estimate on the exact physical launch shape."""
    from .scaling import executable

    compiled = None

    def run(*args):
        nonlocal compiled
        if compiled is None:
            compiled, measurement = executable(fn, args)
            profile.update(measurement)
            print("Wide evolution layout", measurement, flush=True)
        return compiled(*args)

    return run


def allocator_peak():
    """Platform allocations have no JAX pool. Use board samples for those runs."""
    if os.environ.get("XLA_PYTHON_CLIENT_ALLOCATOR") == "platform":
        return None
    stats = jax.devices()[0].memory_stats() or {}
    return stats.get("peak_bytes_in_use")


def block(rows, dual, prepare, evolve, project, *, progress=None):
    """Retain the full output history for the batch until all pairs consume it."""
    if len(rows) % 2 or rows.ndim != 2 or rows.shape[1] != 27 or len(rows) < 2:
        raise ValueError("Use a nonempty even number of full parameter rows")
    inputs = [rows[i : i + 2] for i in range(0, len(rows), 2)]
    start = time.perf_counter()
    physical, backgrounds = zip(*(prepare(x, dual) for x in inputs), strict=True)
    args = jax.block_until_ready(concatenate(physical))
    save_grids = tuple(p[-1] for p in physical)
    del physical
    before = time.perf_counter()
    output = jax.block_until_ready(evolve(*args))
    after = time.perf_counter()
    history, counters = output[:2]
    del output, args
    if history.shape != (5 if dual else 1, len(rows), 200, 500, 25):
        raise ValueError("Expected all times and retained fields for a single wide batch")
    checks = np.asarray(counters)
    if progress:
        progress("synchronized evolution")
    if checks.shape != (len(rows), 200, 4):
        raise ArithmeticError("Unexpected counter layout in the wide solve")
    failed = (checks[..., 0] != 0) | (checks[..., 3] != 500)
    if np.any(failed):
        indices = np.column_stack((np.argwhere(failed)[:10], checks[failed][:10]))
        raise ArithmeticError(
            f"Invalid mode in the wide solve ({int(failed.sum())} failures). "
            f"First [chain, mode, status, trials, rejects, saves] {indices}"
        )
    results = []
    for n, (x, bg, times) in enumerate(zip(inputs, backgrounds, save_grids, strict=True)):
        h = jax.lax.slice_in_dim(history, 2 * n, 2 * n + 2, axis=1)
        result = jax.block_until_ready(project(x, h, times, *bg))
        results.append(result)
        if progress:
            progress(f"synchronized pair {n + 1}")
    result = jax.block_until_ready(join(results))
    finish = time.perf_counter()
    if progress:
        progress("joined all pairs")
    timing = dict(
        total_s=finish - start,
        prepare_s=before - start,
        evolution_s=after - before,
        finish_s=finish - after,
        attempts=int(checks[..., 1].sum()),
        rejected=int(checks[..., 2].sum()),
        history_bytes=int(history.nbytes),
        peak_bytes=allocator_peak(),
    )
    # The NumPy copy above is only for error inspection. Preserve the device
    # array in the result so the caller can check placement on every leaf.
    return dict(**result, rows=rows, stats=counters), timing


def kernel(pe, grid, backend, count, dual, width, drop, wave_tiles=1):
    from research.planck.hmc.operator.device.binding import make_call
    from research.planck.hmc.operator.device.options import Evolution

    if backend == "cuda":
        settings = Evolution("rodas5p", align_events=True, descending=True, register_factors=True)
        launch = make_call(pe, grid, 4 if dual else 0, warp=True, evolution=settings)

        def run(*args):
            return launch(*args, pe.k_axis_perturbations)
    else:
        from .evolution import Options, solve

        settings = Options(
            compact=True,
            scan_phases=True,
            drop_frozen=drop,
            max_directions_per_thread=width,
            wave_tiles=wave_tiles if dual else 1,
        )
        run = solve(np.asarray(pe.k_axis_perturbations), count, settings)
    return jax.jit(run), asdict(settings)


def pipeline(data, args):
    from endpoint import Endpoint
    from projection.radial import projector
    from research.planck.hmc.operator.device.coefficients import Grid
    from research.planck.hmc.operator.device.stages import interfaces
    from score import make_force, pullback
    from target import build_target

    report = begin(args.out, args.backend, ["modax-solvers", "numba-enzyme-cuda"])
    if args.backend == "modax":
        import modax

        from .step_limit import describe

        modax.set_precision("double")
        report["kernel"] = describe()
        if report["kernel"]["max_step"] != 0.03 or modax.target != "cuda":
            raise ValueError("Use the FP64 CUDA backend and the matched modax ceiling")
    spec = json.loads((Path(__file__).parents[2] / "nuisance.json").read_text())
    order, _, scale, score, _ = build_target(data, spec)
    force = make_force(score)
    indices, points, _ = positions(args.positions, len(order), 4)
    points = points.reshape(-1, len(order))[:32]
    if len(points) != 32 or np.unique(points[:, :4], axis=0).shape[0] != 32:
        raise ValueError("Expected 32 distinct sets of background parameters")
    rows = jax.block_until_ready(jnp.asarray(points))
    solver, report["setup_s"] = measured(Endpoint, rows[:2, :6])
    pe = solver.model.PE
    grid = Grid()
    encode, decode = interfaces(pe, grid)
    report.update(
        parameters=order,
        scales=np.asarray(scale).tolist(),
        projection=solver.projection.options(),
        components=["Plik", "Commander", "SimAll", "prior"],
        rows_sha256=digest(points),
        wave_sha256=digest(pe.k_axis_perturbations),
        rounds=indices[:8].tolist(),
        allocator=os.environ.get("XLA_PYTHON_CLIENT_ALLOCATOR"),
        producer_batch=2,
        projection_batch=2,
    )
    snapshot(args.out, report)

    def prepare(x, dual):
        z, dz, dp = solver.background(x[:, :6], dual)
        return encode(z, dz), (z, dz, dp)

    for dual, counts in ((False, (8, 16, 32)), (True, (8, 16))):
        projection = projector(solver.model.SS, dual)

        def project(x, h, t, z, dz, dp):
            pt, dpt = decode(h, t, z, dz)
            c, jac = projection(solver.table, z, dz, dp, pt, dpt, solver.angular)
            if jac is None:
                return dict(c=c, parts=score(x, c))
            parts, gx, gc = force(x, c)
            return dict(c=c, jac=jac, parts=parts, gx=gx, gc=gc, grad=pullback(gx, gc, jac))

        for count in counts:
            tag = ("dual" if dual else "value") + "_" + str(count)
            started = time.time()
            fn, settings = kernel(
                pe, grid, args.backend, count, dual, args.width, args.drop_frozen, args.wave_tiles
            )
            layout = {}
            fn = instrument(fn, layout)
            values = []

            def progress(line):
                print("Wide first", args.backend, tag, line, flush=True)

            for i in range(1 + args.warm):
                result, cost = block(
                    rows[:count], dual, prepare, fn, project, progress=progress if i == 0 else None
                )
                if any(t.devices() != {solver.gpu} for t in result.values()):
                    raise RuntimeError("Expected all projected values on GPU")
                if i == 0:
                    reference = jax.device_get(result)
                else:
                    for k in ("parts", "c", "stats") + (("grad", "jac") if dual else ()):
                        np.testing.assert_allclose(
                            result[k], reference[k], rtol=1.0e-12, atol=1.0e-10
                        )
                print(
                    "Wide", args.backend, tag, i, cost["evolution_s"], cost["total_s"], flush=True
                )
                values.append(cost)
                del result
            entry = report["calls"][tag] = dict(
                layout=layout,
                start=started,
                end=time.time(),
                options=settings,
                first=values[0],
                warm=values[1:],
            )
            entry["median"] = {
                k: float(np.median([v[k] for v in values[1:]]))
                for k in ("total_s", "prepare_s", "evolution_s", "finish_s")
            }
            archive(args.out, tag, reference)
            snapshot(args.out, report)
    report.update(end=time.time())
    snapshot(args.out, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("cuda", "modax"))
    parser.add_argument("positions", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--width", type=int, choices=(1, 2, 4), default=4)
    parser.add_argument("--drop-frozen", action="store_true")
    parser.add_argument(
        "--wave-tiles",
        type=int,
        default=1,
        help="Number of sequential wavenumber tiles for joint modax calls only",
    )
    parser.add_argument("--warm", type=int, default=3)
    opt = parser.parse_args()
    if (
        opt.warm < 1
        or not 1 <= opt.wave_tiles <= 200
        or (opt.backend == "cuda" and (opt.width != 4 or opt.drop_frozen or opt.wave_tiles != 1))
    ):
        parser.error("Need warm measurements and backend-specific options")
    pipeline(opt.data, opt)
