"""Isolate trajectory ownership, active state count and the linear system backend."""

import time

import jax
import jax.numpy as jnp
import numpy as np

from common import measured, save, snapshot
from projection.radial import projector
from research.planck.hmc.operator.device.source import kernel_source
from research.planck.hmc.operator.device.stages import interfaces
from research.planck.hmc.operator.device.thread import source


def kernels(pe, grid):
    import cupy as cp

    results = {}
    for key in ("warp", "complete", "pcr", "sparse", "sparse_mixed", "sparse_fp32"):
        t = time.perf_counter()
        if key == "warp":
            code = kernel_source(pe, grid, 0, warp=True, align_events=True,
                                 descending=True, method="rodas5p", register_factors=True)
        else:
            algorithm, _, precision = key.partition("_")
            code = source(pe, grid, algorithm, precision or "fp64")
        mode = "evolve" if key == "warp" else "independent"
        fn = cp.RawKernel(code, mode, options=("--std=c++17",))
        fn.compile()
        info = dict(compile_s=time.perf_counter()-t, registers=int(fn.num_regs),
                    shared_bytes=int(fn.shared_size_bytes), local_bytes=int(fn.local_size_bytes))
        results[key] = fn, info
        print(key, info, flush=True)
    return results


def compare(out, solver, grid, batch, original, widths=(2, 4, 8, 16)):
    """Repeat a *pair* only for kernel scaling. Project two distinct physical skies."""
    import cupy as cp

    pe, ss, dev = solver.model.PE, solver.model.SS, solver.gpu
    store = dict(widths={}, batch="Tiled first pair, no additional independent samples")
    bench = kernels(pe, grid)
    store["build"] = {k: v for k, (_, v) in bench.items()}
    encode, decode = interfaces(pe, grid)
    project = projector(ss, False)
    z, dz, dp = solver.background(jnp.asarray(batch[:, :6]), False)
    args = encode(z, dz)
    cols, _ = pe._table_layout()
    n = pe.specs["n_lna_PE"]
    num = 103 if cols is None else len(cols)
    count = len(pe.k_axis_perturbations)
    device_waves = jax.device_put(pe.k_axis_perturbations, dev)
    waves = cp.ascontiguousarray(cp.from_dlpack(device_waves))
    inputs = [cp.ascontiguousarray(cp.from_dlpack(v)) for v in jax.block_until_ready(args)]
    stream = cp.cuda.get_current_stream()
    for width in widths:
        if len(batch) != 2 or width % len(batch):
            raise ValueError("Expected a pair and even widths")
        copies = width//2
        tiled = tuple(cp.concatenate([v]*copies, axis=1) if copies>1 else v for v in inputs)
        blocks = width*count
        dest = cp.empty((1, width, count, n, num), dtype=cp.float64)
        stats = cp.empty((width, count, 4), dtype=cp.int32)
        core = (*tiled, waves, dest, stats, np.int32(count), np.int32(grid.size), np.int32(n))
        cases = store["widths"][width] = {}

        def launch(key):
            fn = bench[key][0]
            stream.synchronize()
            t = time.perf_counter()
            if key == "warp":
                fn((blocks,), (128,), core)
            else:
                fn(((blocks+31)//32,), (32,), (*core, np.int32(width)))
            stream.synchronize()
            return time.perf_counter()-t

        ref = None
        for key in bench:
            dest.fill(cp.nan)
            stats.fill(-1)
            cases[key] = record = dict(cold_s=launch(key), warm_s=[])
            status = stats.get()
            if np.any(status[..., 0]) or not np.all(status[..., 3] == n):
                failures = status[(status[..., 0] != 0) | (status[..., 3] != n)]
                record["failed_count"] = len(failures)
                record["first_errors"] = failures[:5].tolist()
                snapshot(out, store)
                if key.startswith("sparse_"):
                    continue
                raise ArithmeticError((key, failures[:5]))
            if not bool(cp.isfinite(dest).all()):
                record["nonfinite"] = True
                snapshot(out, store)
                if key.startswith("sparse_"):
                    continue
                raise ArithmeticError(f"Nonfinite {key} history")
            if ref is None:
                ref = dest[:, :2].copy()
            rel = cp.sqrt(cp.sum((dest[:, :2]-ref)**2, axis=(-2, -1))/
                          cp.sum(ref**2, axis=(-2, -1)))
            record.update(largest_relative_norm=float(cp.max(rel)),
                          trials=int(status[..., 1].sum()), rejects=int(status[..., 2].sum()))
            if width == 2:
                # Use a distinct allocation. Later kernel launches overwrite dest.
                history = jax.dlpack.from_dlpack(dest.copy())
                (pt, dpt), _ = measured(decode, history, args[-1], z, dz)
                (c, _), _ = measured(project, solver.table, z, dz, dp, pt, dpt, solver.angular)
                save(out, f"thread_{key}", x=batch, c=c, status=status)
                record["max_abs_Cl_vs_XLA"] = float(np.max(abs(np.asarray(c)-original)))
            else:
                for i in range(2, width, 2):
                    if not bool(cp.array_equal(dest[:, i:i+2], dest[:, :2])):
                        raise ArithmeticError("Repeated inputs produced different trajectories")

        valid = [k for k, v in cases.items() if "trials" in v]
        for repeat in range(4):
            for key in (valid if repeat%2 else reversed(valid)):
                cases[key]["warm_s"].append(launch(key))
        for key in valid:
            item = cases[key]
            item["trajectories_per_s"] = float(blocks/np.median(item["warm_s"]))
        del core, dest, tiled, stats, ref
        print("Batch", width, {k: round(np.median(cases[k]["warm_s"]), 6) for k in valid},
              flush=True)
        snapshot(out, store)
    return store
