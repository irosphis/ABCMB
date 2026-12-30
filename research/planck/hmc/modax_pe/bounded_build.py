"""Retain thermal executables, release one-use traces before compiling live chains.

Use in a dedicated worker. Clearing JAX's process caches while other programs are
compiling, or while a background callback is pending, is not supported here.
"""

import ctypes
import gc
from pathlib import Path
import time

import jax


def resident():
    """Linux worker footprint in KiB, distinct from device allocator statistics."""
    try:
        rows = Path("/proc/self/status").read_text().splitlines()
    except OSError:
        return {}
    names = ("VmRSS", "VmHWM", "RssAnon", "RssFile")
    return {
        k: int(value.split()[0])
        for row in rows
        for k, _, value in [row.partition(":")]
        if k in names
    }


def retain_pair(background, example, dual, *, tau_only=False):
    """Keep a CPU executable with exactly the original two-row call boundary.

    Equinox filters the booleans as static arguments. Bind and check them
    here because changing a static argument of an AOT object is unsafe.
    """
    if example.ndim != 2 or example.shape[1] != 6 or len(example) < 2 or len(example) % 2:
        raise ValueError("Require complete pairs of physical cosmologies")
    if type(dual) is not bool or (tau_only and not dual):
        raise ValueError("Use a derivative for the optical response")
    cpu = jax.devices("cpu")[0]
    options = {"tau_only": True} if tau_only else {}
    with jax.default_device(cpu):
        pair = jax.device_put(example[:2], cpu)
        program = background.lower(pair, dual, **options).compile()

    def invoke(x, diff):
        if (
            diff is not dual
            or x.shape != pair.shape
            or x.dtype != pair.dtype
            or x.devices() != {cpu}
        ):
            raise ValueError("Invalid CPU thermal pair")
        return program(x, dual, **options)

    return invoke


def retire(stage, report, ahead=None):
    """Drop one-use JAX executables after synchronized diagnostics, before lowering."""
    if ahead is not None and ahead.pending is not None:
        raise RuntimeError("Finish the thermal queue before releasing compilation state")
    start = time.perf_counter()
    jax.effects_barrier()
    before = resident()
    jax.clear_caches()
    gc.collect()
    trim = getattr(ctypes.CDLL(None), "malloc_trim", None)
    # glibc may retain freed arenas in the process even after a full collection.
    if trim is not None:
        trim(ctypes.c_size_t(0))
    record = dict(
        stage=stage,
        before_KiB=before,
        after_KiB=resident(),
        trim_supported=trim is not None,
        elapsed_s=time.perf_counter() - start,
    )
    report.setdefault("build_releases", []).append(record)
    print("Retired compiler state", record, flush=True)
