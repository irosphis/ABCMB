"""Time two HyRex integrators in identical two-worker groups and audit their outputs."""

import argparse
from importlib.metadata import version
import os
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np
from research.planck.hmc.operator.device.coefficients import FIELDS, PAD, Grid
from research.planck.hmc.operator.device.stages import interfaces

from .endpoint_batch import read
from .pipeline import prepare_pairs
from .thermal_device_replay import model_at, timed, audit, compare, write
from .thermal_workers import parallel_background


def coefficients(errors, reference, trial):
    """Also bound the RSA terms over a superset of the active polynomial stencils."""
    grid = Grid()
    left, right = reference[0], trial[0]
    count = left[0].size // (grid.size * PAD)
    a, b = (np.asarray(v[0]).reshape(count, grid.size, PAD) for v in (left, right))
    switch = np.minimum(*(np.asarray(v[2]).reshape(count, -1).min(1) for v in (left, right)))
    active = np.asarray(grid.knots())[None, :] >= switch[:, None] - 4 / grid.rate
    for i, name in enumerate(FIELDS):
        if name.startswith("RSA_"):
            compare(errors, name + "_active", a[..., i][active], b[..., i][active])
            compare(errors, name, a[..., i], b[..., i])
        elif name in ("OPACITY", "DRAG", "SOUND"):
            compare(errors, name, a[..., i], b[..., i])


def order(i):
    return (0, 1, 1, 0) if i % 2 == 0 else (1, 0, 0, 1)


def replay(path, out, groups=72):
    if jax.default_backend() != "cpu" or not jax.config.x64_enabled:
        raise ValueError("Use an FP64 CPU process")
    x, _, _, src = read(path, population=True)
    if not 2 <= groups <= len(x) or x.shape[1] != 16:
        raise ValueError("Use at least two groups of sixteen physical rows")
    ids = np.linspace(0, len(x) - 1, groups, dtype=int)
    rows = np.ascontiguousarray(x[ids, :, :6])
    model, setup = timed(model_at, jnp.asarray(rows[0]))
    print("Model", setup, flush=True)
    report = dict(
        cpu_threads=len(os.sched_getaffinity(0)),
        workers=2,
        methods=["Kvaerno3", "Rodas5P"],
        versions={name: version(name) for name in ("jax", "modax-solvers", "hyrexy", "diffrax")},
        model_s=setup,
        stream_sha256=src,
        groups=ids.tolist(),
        setup_s=[],
        errors={},
        trials=[],
    )
    encode, _ = interfaces(model.PE, Grid())
    calls, transfers = [], []
    for use_rodas in (False, True):
        started = time.perf_counter()
        (call, unpack), fmt = parallel_background(
            model, rows[0], thermal_rodas=use_rodas, bounded=True
        )
        report["setup_s"].append(time.perf_counter() - started)
        if report.setdefault("layout", fmt) != fmt:
            raise RuntimeError("The physical transfer layouts disagree")
        calls.append(call)
        transfers.append(prepare_pairs(unpack, encode))
        print("Producer", use_rodas, report["setup_s"][-1], flush=True)

    for i, block in enumerate(rows):
        elapsed = [[], []]
        output = [None, None]
        for j in order(i) if i else (0, 1):
            output[j], duration = timed(calls[j], block)
            elapsed[j].append(duration)
        packed = [jax.block_until_ready(fn(y)) for fn, y in zip(transfers, output, strict=True)]
        audit(report["errors"], *packed)
        coefficients(report["errors"], *packed)
        if i:
            report["trials"].append(elapsed)
        print("Group", ids[i], np.mean(elapsed, axis=1), flush=True)
        write(out, report)
    t = np.mean(report["trials"], axis=-1)
    ratio = t[:, 0] / t[:, 1]
    report.update(
        paired_median=float(np.median(ratio)),
        faster_rodas=int(np.sum(ratio > 1)),
        median_s=dict(kvaerno3=float(np.median(t[:, 0])), rodas5p=float(np.median(t[:, 1]))),
    )
    print("Ready", report["median_s"], report["faster_rodas"], flush=True)
    write(out, report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--groups", type=int, default=72)
    args = p.parse_args()
    replay(args.inputs, args.out, args.groups)
