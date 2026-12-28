"""Shared synchronized timing and data contracts for the three back ends."""

import os
import time
from hashlib import sha256
from importlib.metadata import version

import jax
import numpy as np

from forward.common import fixture, measured, save, snapshot

FIELDS = ("table", "start", "cut", "initial", "saves")
SCALES = np.array([0.00005, 0.00035, 0.0011, 0.0024])


def inputs(finite=True):
    rows = fixture()[0]
    yield "value", rows, False
    if finite:
        for j, scale in enumerate(SCALES):
            for i, h in enumerate((0.4, 0.12, 0.04)):
                pair = np.repeat(rows[:1], 2, axis=0)
                pair[:, j] += scale * h * np.array([1.0, -1.0])
                yield f"fd_{j}_{i}", pair, False
    yield "dual", rows, True


def begin(directory, name, packages=()):
    if (directory / "summary.json").exists():
        raise FileExistsError(directory)
    (gpu,) = jax.devices()
    if gpu.platform != "gpu" or not jax.config.x64_enabled:
        raise RuntimeError("Expected a single GPU and x64 JAX preprocessing")
    record = {
        "name": name,
        "device": gpu.device_kind,
        "jax": jax.__version__,
        "pid": os.getpid(),
        "start": time.time(),
        "packages": {p: version(p) for p in packages},
        "calls": {},
    }
    snapshot(directory, record)
    return record


def timed(f, args, warm=0):
    """Benchmark the same resident inputs and keep one synchronized output."""
    epoch = time.time()
    value, first = measured(f, *args)
    seconds = []
    for _ in range(warm):
        del value
        value, elapsed = measured(f, *args)
        seconds.append(elapsed)
    memory = jax.devices()[0].memory_stats() or {}
    stats = {
        "start": epoch,
        "end": time.time(),
        "first_s": first,
        "warm_s": seconds,
        "peak_bytes": memory.get("peak_bytes_in_use"),
        "live_bytes": memory.get("bytes_in_use"),
    }
    if seconds:
        stats["median_s"] = float(np.median(seconds))
    return value, stats


def digest(a):
    return sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def record(directory, cache, report, label, h, stats, row, *, work=None, extra=None):
    """Write full histories to local scratch and small counters to the result directory."""
    data = report["calls"][label] = dict(row)
    scratch = cache / report["name"]
    scratch.mkdir(exist_ok=True, parents=True)
    if h.shape != (5 if label == "dual" else 1, 2, 200, 500, 25):
        raise ValueError(f"Wrong output shape {h.shape}")
    if h.devices() != {jax.devices()[0]}:
        raise ValueError("History is on the wrong device")
    values = {"sample": h[:, :, [30, 88, 119, 147, 199], ::50]}
    if stats is not None:
        status = np.asarray(stats)
        invalid = np.any((status[..., 0] != 0) | (status[..., 3] != 500))
        if invalid:
            data["invalid"] = np.argwhere((status[..., 0] != 0) | (status[..., 3] != 500)).tolist()
            save(directory, label + "_failed", status=status)
            snapshot(directory, report)
            raise ArithmeticError(f"Failed trajectories for {label}")
        data.update(attempts=int(status[..., 1].sum()), rejected=int(status[..., 2].sum()))
        values["stats"] = status
    if work is not None:
        values["work"] = work
    if extra:
        values.update(extra)
    raw = np.asarray(h)
    if not np.isfinite(raw).all():
        raise ArithmeticError(f"Nonfinite {label} history")
    np.save(scratch / (label + ".npy"), raw, allow_pickle=False)
    data["history_sha256"] = digest(raw)
    save(directory, label, **values)
    snapshot(directory, report)
    print(
        report["name"],
        label,
        data["evolution"].get("median_s", data["evolution"]["first_s"]),
        data.get("attempts"),
        flush=True,
    )
