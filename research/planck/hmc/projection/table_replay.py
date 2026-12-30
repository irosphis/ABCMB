"""Compare all radial entries on one device without mixing in perturbation solves."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from . import common_grid, shared_sky


def check(cache, compact):
    """Count bit changes, including the sign bit on zeros, with bounded host copies."""
    if len(cache.tables) != len(compact.tables) or not cache.tables:
        raise ValueError("Different tile counts")
    for key in ("chi", "measure"):
        np.testing.assert_array_equal(getattr(cache, key), getattr(compact, key))
    signatures = [sha256(), sha256()]
    changed = entries = 0
    largest = 0.0
    for x, y in zip(cache.tables, compact.tables, strict=True):
        if x.shape != y.shape or x.dtype != y.dtype or x.dtype != jnp.float32:
            raise ValueError("Expected aligned, single-precision radial tiles")
        a, b = np.asarray(x), np.asarray(y)
        for h, v in zip(signatures, (a, b), strict=True):
            if not np.isfinite(v).all():
                raise ArithmeticError("Nonfinite radial table")
            h.update(np.ascontiguousarray(v))
        changed += int(np.count_nonzero(a.view(np.uint32) != b.view(np.uint32)))
        entries += x.size
        largest = max(largest, float(np.max(np.abs(a - b))))
        del a, b
    return dict(
        entries=entries,
        changed=changed,
        maximum=largest,
        sha256=[h.hexdigest() for h in signatures],
    )


def run(path):
    from boltzmann import prepare
    from modax_pe.common_endpoints import cheaper_storage
    from modax_pe.measure import digest

    device = jax.devices()[0]
    if not jax.config.x64_enabled or device.platform != "gpu":
        raise ValueError("Expected a CUDA device with FP64 enabled")
    with np.load(path, allow_pickle=False) as data:
        chi, measure, rows = [data[k] for k in ("chi", "measure", "rows")]
    key = digest((chi, measure))
    if key != "a7933da4b2f20a78876827c72fcf8b9b413988cdecdabfff67aa609fe098acf2":
        raise ValueError("Use the measured fiducial distances and weights")
    ss = prepare([rows], grid="sparse", external_ode=True).SS
    settings = shared_sky.Schedule(radials=3, bounded=True, reduce_waves=True, order=6)
    args = ss, jax.device_put(chi, device), jax.device_put(measure, device), settings
    # The explicit comparison assembly retains both versions. Time the
    # casts separately. Do not compare cold compilation with a warm call.
    start = perf_counter()
    blocks, master = shared_sky.build(*args, dtype=jnp.float64)
    first = perf_counter()
    separate, _, _ = cheaper_storage((master, None, None))
    cast = perf_counter()
    del master
    layout, streamed = shared_sky.build(*args, dtype=jnp.float64, store_single=True)
    done = perf_counter()
    if blocks != layout or len(blocks) != 13:
        raise ValueError("Changed physical wave tiles")
    info = common_grid.storage_info(streamed, True)
    if info["table_bytes"] != 1558987776:
        raise ValueError("Unexpected number of tabulated entries")
    return dict(
        device=device.device_kind,
        jax=jax.__version__,
        reference_sha256=key,
        blocks=blocks,
        storage=info,
        build_cold_s=first - start,
        cast_s=cast - first,
        streamed_warm_s=done - cast,
        comparison=check(separate, streamed),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    result = run(args.input)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("Compared", result["comparison"], flush=True)
