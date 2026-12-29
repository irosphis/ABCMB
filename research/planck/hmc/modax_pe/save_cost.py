"""Paired physical evolution measurements before launching a split HMC trajectory."""

from dataclasses import replace
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from .evolution import solve
from .measure import digest


@jax.jit
def differences(left, right):
    h, stats, counts = left
    other, code, work = right
    if h.ndim != 5 or h.shape != other.shape or h.shape[0] != 5:
        raise ValueError("Compare one primal and four physical columns")
    ok = jnp.all(stats == code) & jnp.all(counts == work)
    ok &= jnp.all((stats[..., 0] == 0) & (stats[..., 3] == h.shape[-2]))
    axes = (1, 2, 3, 4)
    error = other - h
    absolute = jnp.max(jnp.abs(error), axis=axes)
    relative = jnp.sqrt(jnp.sum(error**2, axis=axes) / jnp.maximum(jnp.sum(h**2, axis=axes), 1e-60))
    return ok, absolute, relative


def compare(rows, groups, prepare, waves, opts):
    """Time synchronized solver calls on shared inputs. Never select a kernel from a draw."""
    if groups < 2 or groups % 2 or len(rows) % groups or rows.shape[1] != 6:
        raise ValueError("Use an even number of independent cosmology groups")
    batch = len(rows) // groups
    labels = ("separate", "merged")
    probe = rows.reshape(groups, batch, 6)
    report = dict(groups=groups, batch=batch, rows_sha256=digest(rows), setup={}, paired=[])
    methods = {}
    for index, sample in enumerate(probe):
        args = jax.block_until_ready(prepare(sample))
        if not index:
            for name in labels:
                config = replace(opts, merge_saves=name == "merged")
                start = perf_counter()
                fn = jax.jit(solve(waves, batch, config)).lower(*args).compile()
                lowered = perf_counter()
                first = jax.block_until_ready(fn(*args))
                report["setup"][name] = dict(
                    compile_s=lowered - start,
                    first_s=perf_counter() - lowered,
                    temp_bytes=int(fn.memory_analysis().temp_size_in_bytes),
                )
                methods[name] = fn
                del first
        # Both solves use exactly the same physical buffers on this iteration.
        times, result = {}, {}
        for name in labels if index % 2 == 0 else labels[::-1]:
            start = perf_counter()
            result[name] = jax.block_until_ready(methods[name](*args))
            times[name] = perf_counter() - start
        ok, absolute, relative = jax.device_get(differences(result["separate"], result["merged"]))
        if not ok or not np.isfinite(relative).all() or not np.isfinite(absolute).all():
            raise ArithmeticError("Changed integration status, adaptive work or nonfinite output")
        report["paired"].append(
            dict(times_s=times, max_abs=absolute.tolist(), relative_l2=relative.tolist())
        )
        del result, args
    report["paired_speedup"] = [
        v["times_s"]["separate"] / v["times_s"]["merged"] for v in report["paired"]
    ]
    return report
