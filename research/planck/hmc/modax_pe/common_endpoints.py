"""Compare three line-of-sight discretizations on exactly the same FP64 histories."""

import argparse
import time
from itertools import permutations
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from projection.options import ANGLE_MAPS

from . import pipeline
from .endpoint_batch import checked_result, physical_kernel, prepare_batch
from .measure import digest, measured, save, snapshot
from .split_model import endpoint_sky

FIDUCIAL = (0.02237, 0.12, 0.674, 0.0544, 3.044522437723423, 0.9649)


def reference(solver, cpu, prep, n, *, with_clock=False):
    """Fix the map in a separate callback before reading experimental rows."""
    rows = np.broadcast_to(np.array(FIDUCIAL, dtype=float), (n, 6)).copy()
    physical, bg = prep(jax.device_put(cpu(rows), solver.gpu))
    chi, measure = pipeline.geometry(solver.model.SS, bg[0], physical[-1])
    if with_clock:
        from projection.compact_projector import clock_at

        return chi[0], measure[0], clock_at(bg[0], physical[-1])
    return chi[0], measure[0]


def cheaper_storage(geometry):
    """Change only table storage and the two radial multiplications."""
    cache, angular, small = geometry

    def cast(t):
        if t.dtype != jnp.float64:
            raise ValueError("Expected FP64 master tables")
        return jax.block_until_ready(t.astype(jnp.float32))

    return cache._replace(tables=tuple(map(cast, cache.tables))), angular, small


def compare(args):
    from projection import common_grid

    log, x, recorded, solver, k, opts, decode, cpu, prep, score = prepare_batch(
        args, refinement=False
    )
    if tuple(log["names"][:6]) != ("omega_b", "omega_c", "h", "tau", "ln1e10As", "ns"):
        raise ValueError("Unexpected physical order")
    device = solver.gpu
    integrate, _ = physical_kernel(k, 16, opts, None)
    before = time.perf_counter()
    method = args.method
    moving, fresh, optical = endpoint_sky(solver, decode, "ordered-" + method)
    jax.block_until_ready(fresh)
    log["moving_setup_s"] = time.perf_counter() - before

    if args.multipoles:
        from projection.multipoles import basis, matrix, replace

        if args.single_tables:
            raise ValueError("The multipole comparison requires one FP64 moving projection")
        nodes, ell = basis(solver.model.SS)
        table, optics, remaining = fresh
        base = np.asarray(optics[1].multipoles)
        np.testing.assert_array_equal(base, matrix(nodes, ell, degree=3, dl=False))
        variants = {}
        matrices = {"moving": base}
        for label, dl in (("quintic", False), ("weighted", True)):
            weights = matrix(nodes, ell, degree=5, dl=dl)
            matrices[label] = weights
            variants[label] = (table, replace(optics, weights), remaining)
        jax.block_until_ready(variants)
        save(args.out, "reference", nodes=nodes, ell=ell, **matrices)
        log.update(
            moving=optical.options(),
            width=2,
            precision="FP64",
            multipole_maps={k: digest(v) for k, v in matrices.items()},
        )
        snapshot(args.out, log)
        print("Shared FP64 moving grid", len(nodes), len(ell), flush=True)
    else:
        (chi, measure), log["fiducial_s"] = measured(reference, solver, cpu, prep, len(x[0]))
        before = time.perf_counter()
        raw, tables, info = common_grid.build(
            solver.model.SS, solver.angular, chi, measure, method=method, lens_width=2, radials=3
        )
        jax.block_until_ready(tables)
        log["common_setup_s"] = time.perf_counter() - before
        common = pipeline.projection(decode, raw, args.width)
        log.update(
            fiducial=FIDUCIAL,
            reference_sha256=digest((chi, measure)),
            common=info,
            moving=optical.options(),
            width=args.width,
            precision="FP64 except optional radial products",
        )
        save(args.out, "reference", chi=chi, measure=measure, rows=np.asarray(FIDUCIAL))
        snapshot(args.out, log)
        print("FP64 grid frozen", info["table_bytes"], log["common_setup_s"], flush=True)

    def lensed(f):
        @jax.jit
        def optics(rows, h, t, bg, geom):
            c, jac = f(h, t, bg, geom)
            if jac is not None or c.dtype != jnp.float64:
                raise ValueError("Use double primal output")
            return c, score(rows, c)

        return optics

    original = lensed(moving)
    layouts = {"moving": (original, fresh)}
    if args.multipoles:
        # Reuse one compiled executable. Only a constant-size array argument changes.
        layouts.update({name: (original, geometry) for name, geometry in variants.items()})
    else:
        shared = lensed(common)
        layouts["common"] = (shared, tables)
        if args.single_tables:
            compact, log["cast_s"] = measured(cheaper_storage, tables)
            layouts["storage32"] = (shared, compact)
    orders = list(permutations(layouts))

    def prepare(i):
        return cpu(x[i, :, :6])

    def consume(i, thermal):
        ((physical, bg), transfer) = measured(prep, jax.device_put(thermal, device))
        rows = jax.device_put(x[i], device)
        (h, status), ode = measured(integrate, *physical)
        order = orders[i % len(orders)]
        timing = dict(
            transfer_s=transfer,
            ode_s=ode,
            order=order,
            trials=int(np.asarray(status[..., 1]).sum()),
            rejected=int(np.asarray(status[..., 2]).sum()),
        )
        timing["status_sha256"] = digest(status)
        for name in order:
            evaluate, geom = layouts[name]
            (c, parts), sky = measured(evaluate, rows, h, physical[-1], bg, geom)
            if any(a.devices() != {device} for a in (c, parts, status)):
                raise RuntimeError("A physical result left the specified GPU")
            result = dict(c=c, parts=parts, stats=status)
            error = checked_result(result, recorded[i])
            # All layouts share this one ODE call. Preserve the per-run audit schema.
            timing[name] = dict(
                project_score_s=sky,
                component_max=error,
                ode_s=ode,
                trials=timing["trials"],
                rejected=timing["rejected"],
            )
            save(args.out, f"{name}_{i:03d}", rows=x[i], recorded=recorded[i], **result)
            del c, parts, result
        timing["peak_bytes"] = device.memory_stats()["peak_bytes_in_use"]
        log["calls"][str(i)] = timing
        log["completed"] = i + 1
        snapshot(args.out, log)
        print(
            "Line of sight",
            i + 1,
            len(x),
            round(ode, 4),
            *(round(timing[s]["project_score_s"], 4) for s in layouts),
            timing["quintic" if args.multipoles else "common"]["component_max"][:3],
            flush=True,
        )
        return None, dict(transfer_s=transfer)

    _, log["queue"] = pipeline.stream(list(range(len(x))), prepare, consume, overlap=True)
    log["end"] = time.time()
    snapshot(args.out, log)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("inputs", "data", "out"):
        p.add_argument(arg, type=Path)
    p.add_argument("--width", type=int, choices=(2, 4, 8, 16), default=16)
    p.add_argument("--method", choices=ANGLE_MAPS, default="combined")
    p.add_argument("--single-tables", action="store_true")
    p.add_argument(
        "--multipoles",
        action="store_true",
        help="Compare the same moving FP64 projector with three pre-lensing power maps",
    )
    compare(p.parse_args())
