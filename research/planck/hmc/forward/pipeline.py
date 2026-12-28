"""Overlap independent ABCMB CPU backgrounds with another group's CUDA solve."""

from concurrent.futures import ThreadPoolExecutor
import time

import jax
import jax.numpy as jnp
import numpy as np


def schedule(chunks, prepare, finish, worker=None):
    """Keep at most one background in flight. Emit results in input order."""
    if not chunks:
        raise ValueError("Empty batch")
    if worker is None:
        return [finish(prepare(x)) for x in chunks]
    prepared = worker.submit(prepare, chunks[0])
    output = []
    for i in range(len(chunks)):
        current = prepared.result()
        if i+1 < len(chunks):
            prepared = worker.submit(prepare, chunks[i+1])
        output.append(finish(current))
    return output


def evaluate(solver, x, score, width, worker):
    """All positions belong to the same round. No speculative chain evolution."""
    if width < 1 or len(x) % width or x.shape[1] != 27:
        raise ValueError("Use an integer number of equally sized 27-parameter groups")
    if False not in solver.stages or x.devices() != {solver.gpu}:
        raise ValueError("Use the bound forward solver on the device holding the positions")
    evolve, project = solver.stages[False]
    cpu = jax.devices("cpu")[0]
    jax.block_until_ready(x)
    stamp = time.perf_counter()
    # Make the small input copies before queuing the first long CUDA kernel.
    inputs = jax.block_until_ready([
        jax.device_put(x[i:i+width, :6], cpu) for i in range(0, len(x), width)
    ])

    def prepare(rows):
        start = time.perf_counter()-stamp
        bg = jax.block_until_ready(solver.background(rows, False))
        return bg, [start, time.perf_counter()-stamp]

    def finish(packet):
        (z, dz, dp), bg_interval = packet
        start = time.perf_counter()-stamp
        p, tangent, status = jax.block_until_ready(evolve(z, dz))
        stats = np.asarray(status)
        if np.any(stats[..., 0]) or np.any(stats[..., 3] != solver.samples):
            raise ArithmeticError("Invalid perturbation history in a pipeline group")
        c, _ = jax.block_until_ready(
            project(solver.table, z, dz, dp, p, tangent, solver.angular))
        return c, stats, bg_interval, [start, time.perf_counter()-stamp]

    packets = schedule(inputs, prepare, finish, worker)
    c = jnp.concatenate([p[0] for p in packets], axis=0)
    parts = jax.block_until_ready(score(x, c))
    seconds = time.perf_counter()-stamp
    if c.devices() != {solver.gpu} or parts.devices() != {solver.gpu}:
        raise RuntimeError("Unexpected result device")
    stats = np.concatenate([p[1] for p in packets])
    return c, parts, stats, dict(seconds=seconds, background=[p[2] for p in packets],
                                 evolution_projection=[p[3] for p in packets])


def benchmark(out, solver, x, score, trials):
    """Compare against the stored full-width calls on the same input sequence."""
    results = {}
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="background") as worker:
        for width in (1, 2):
            passes = results[width] = []
            for i in range(trials+1):
                with np.load(out/f"extended_primal_4_{i}.npz") as data:
                    positions = data["x"]
                    reference = data["c"], data["parts"]
                np.testing.assert_array_equal(positions, x[(np.arange(4)+i*4) % len(x)])
                rows = jax.device_put(positions, solver.gpu)
                record, outputs = {}, {}
                for parallel in ((False, True) if i % 2 == 0 else (True, False)):
                    c, parts, stats, cost = evaluate(solver, rows, score, width, worker if parallel else None)
                    record["overlap" if parallel else "serial"] = cost
                    outputs[parallel] = (np.asarray(c), np.asarray(parts), stats)
                for a, b in zip(outputs[False], outputs[True], strict=True):
                    if not np.all(np.isfinite(a)):
                        raise ArithmeticError("Nonfinite output")
                    np.testing.assert_array_equal(a, b)
                c, parts, stats = outputs[True]
                record.update(max_abs_cl=float(np.max(abs(c-reference[0]))),
                              max_abs_component=float(np.max(abs(parts-reference[1]))),
                              trials=int(stats[..., 1].sum()))
                passes.append(record)
                print("Overlap", width, i, round(record["serial"]["seconds"], 6),
                      round(record["overlap"]["seconds"], 6), flush=True)
    return results
