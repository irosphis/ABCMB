"""Use two concurrent, independently terminating vector batches for the host producer."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np
from research.planck.hmc.operator.device.coefficients import Grid
from research.planck.hmc.operator.device.stages import interfaces

from . import thermal_device
from .bridge import host_tree
from .endpoint_batch import read
from .pipeline import prepare_pairs
from .stream import paired_background
from .thermal_device_replay import model_at, timed, audit, write
from .thermal_values import producer


def split_groups(fn, width, workers):
    """An adaptive lane never waits for a trajectory in the other half of a batch."""
    if width < 2 or workers < 1 or width % (2 * workers):
        raise ValueError("Every worker must return complete physical pairs")

    def run(x):
        if x.shape != (width, 6):
            raise ValueError("Expected all physical inputs in chain order")

        def task(rows):
            with jax.default_device(jax.devices("cpu")[0]):
                return jax.block_until_ready(fn(rows))

        with ThreadPoolExecutor(workers) as pool:
            pieces = pool.map(task, tuple(x.reshape(workers, width // workers, 6)))
            return jax.tree.map(lambda *a: jnp.concatenate(a), *pieces)

    return run


def parallel_background(
    model, example, *, workers=2, split=True, ahead=None, bounded=False, thermal_rodas=False
):
    """Keep the two-buffer ABI for a single group of chain positions."""
    width = len(example)
    if workers < 1 or width % (2 * workers):
        raise ValueError("Split the group into complete pairs per worker")
    cpu = jax.devices("cpu")[0]
    with jax.default_device(cpu):
        fun = thermal_device.build(
            model, width // workers, parallel_saves=True, thermal_rodas=thermal_rodas
        )
        if bounded:
            fun = fun.lower(jax.device_put(example[: width // workers], cpu)).compile()
    return host_tree(
        split_groups(fun, width, workers), example, split=split, ahead=ahead, endpoint=True
    )


def replay(path, out):
    if jax.default_backend() != "cpu" or not jax.config.x64_enabled:
        raise ValueError("Use an FP64 CPU process")
    x, _, _, src = read(path, population=True)
    ids = np.r_[0, np.linspace(1, len(x) - 1, 12, dtype=int)]
    rows = np.ascontiguousarray(x[ids, :, :6])
    if rows.shape[1:] != (16, 6):
        raise ValueError("Use sixteen physical rows per group")
    model, setup = timed(model_at, jnp.asarray(rows[0]))
    report = dict(
        cpu_threads=len(os.sched_getaffinity(0)),
        workers=2,
        jax=jax.__version__,
        model_s=setup,
        stream_sha256=src,
        groups=ids.tolist(),
        errors={},
        trials=[],
    )
    first = producer(model, "opacity", thermal_lu=True)
    started = time.perf_counter()
    (base, unpack), layout = paired_background(first, rows[0], dual=False, workers=2, split=True)
    report["paired_setup_s"] = time.perf_counter() - started
    print("Pairs", report["paired_setup_s"], flush=True)
    started = time.perf_counter()
    (new, _), fmt = parallel_background(model, rows[0])
    report["split_setup_s"] = time.perf_counter() - started
    if fmt != layout:
        raise RuntimeError("The physical transfer layouts disagree")
    report["layout"] = layout
    encode, _ = interfaces(model.PE, Grid())
    finish = prepare_pairs(unpack, encode)
    warm = rows[0]
    for fn in (base, new):
        finish(fn(warm))[0][-1].block_until_ready()
    for i, x in enumerate(rows[1:]):
        trials = [[], []]
        output = [None, None]
        for j in (0, 1, 1, 0) if i % 2 == 0 else (1, 0, 0, 1):
            output[j], duration = timed((base, new)[j], x)
            trials[j].append(duration)
        audit(report["errors"], *(finish(y) for y in output))
        report["trials"].append(trials)
        print("Group", ids[i + 1], np.mean(trials, axis=1), flush=True)
        write(out, report)
    t = np.mean(report["trials"], axis=-1)
    ratio = t[:, 0] / t[:, 1]
    report.update(
        paired_median=float(np.median(ratio)),
        faster_split=int(np.sum(ratio > 1)),
        median_s=dict(pairs=float(np.median(t[:, 0])), split=float(np.median(t[:, 1]))),
    )
    print("Ready", report["median_s"], report["faster_split"], flush=True)
    write(out, report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    replay(args.inputs, args.out)
