"""Replay the same encoded starts through one or two physical launches."""

import jax
import jax.numpy as jnp
import numpy as np

from .measure import measured
from .value_cost import two_calls


def padded(work, rows):
    """Count warp iteration slots under equal cost per attempt, excluding work inside each step."""
    if rows not in (16, 32) or work.ndim != 4 or work.shape[0] != 32 or work.shape[-2:] != (4, 3):
        raise ValueError("Expected 32 trajectories per wave and four sets of counters")
    # Separate reader calls run separate grids. Each grid consists of
    # decreasing wave number, then contiguous positions for that wave.
    attempts = work[:, ::-1, :, 2].astype(np.int64)
    launched = attempts.reshape(32 // rows, rows, -1, 4).swapaxes(1, 2)
    if launched.shape[1] * rows % 32:
        raise ValueError("Partial warps are outside the measured layout")
    return launched.reshape(-1, 32, 4).max(axis=1).sum(axis=0) * 32


def verify(stats, work, samples):
    if (
        stats.shape != (*work.shape[:2], 4)
        or np.any(stats[..., 0] != 0)
        or np.any(stats[..., 3] != samples)
        or np.any(work < 0)
    ):
        raise ArithmeticError("Unsuccessful physical trajectory")
    np.testing.assert_array_equal(stats[..., 1], work[..., 2].sum(-1))
    np.testing.assert_array_equal(stats[..., 2], work[..., 1].sum(-1))


@jax.jit
def discrepancies(first, second):
    if first.shape != second.shape or first.dtype != second.dtype or first.dtype != jnp.float64:
        raise ValueError("Expected the same FP64 retained history layout")
    return jnp.count_nonzero(first != second), jnp.max(jnp.abs(first - second))


def observer_images(options, count, *, guarded=True):
    """Check the generated SSS launch, including the early prefix and five-field hook."""
    from dataclasses import replace
    from .reader import gpu_resources

    records = []
    for phase in (0, 2, 3):
        config = replace(
            options,
            lu="fp32",
            split_quotients=True,
            window_control=guarded and phase == 0,
            max_directions_per_thread=1,
        )
        info = gpu_resources(config, 0, count, phase, physical_sources=True)
        block, grid = (int(np.prod(info[k])) for k in ("block", "grid"))
        records.append(
            dict(phase=phase, block=block, grid=grid, trajectories=count, resources=info)
        )
    return records


def paired_observer(narrow, *args):
    """Run two complete observer batches with the original physical time tables."""
    *physical, z = args

    def split(a):
        if a.shape[1] != 32:
            raise ValueError("Require 32 physical rows on axis one")
        return a.reshape(a.shape[0], 2, 16, *a.shape[2:]).swapaxes(0, 1)

    def background(a):
        if a.shape[0] != 32:
            raise ValueError("Require 32 background rows on axis zero")
        return a.reshape(2, 16, *a.shape[1:])

    inputs = (*map(split, physical), jax.tree.map(background, z))
    h, stats, work = jax.lax.map(lambda group: narrow(*group), inputs)
    return (
        h.swapaxes(0, 1).reshape(h.shape[1], 32, *h.shape[3:]),
        stats.reshape(32, *stats.shape[2:]),
        work.reshape(32, *work.shape[2:]),
    )


def compare(starts, prepare, wide, narrow, samples, *, five=False):
    """Pay for the host history once per distinct group. Exclude it from both timings."""
    if starts.shape not in ((32, 6), (64, 6)):
        raise ValueError("Expected one or two complete groups of cosmologies")
    control = two_calls(narrow, counters=True)

    def halves(*physical):
        if five:
            return paired_observer(narrow, *physical)
        return control(*physical, None)

    calls = {"16": jax.jit(halves), "32": jax.jit(wide)}
    report = dict(first={}, groups=[])
    for i, group in enumerate(starts.reshape(-1, 32, 6)):
        physical, background = prepare(group)
        arrays = jax.block_until_ready((*physical, background[0]) if five else physical)
        if i == 0:
            for label, call in calls.items():
                output, report["first"][label] = measured(call, *arrays)
                del output
        sets = []
        for r in range(4):
            order = ["16", "32"] if (i + r) % 2 == 0 else ["32", "16"]
            results, times = {}, {}
            for label in order:
                results[label], times[label] = measured(calls[label], *arrays)
            h0, s0, w0 = results["16"]
            h1, s1, w1 = results["32"]
            different, residual = jax.device_get(discrepancies(h0, h1))
            if not np.isfinite(residual):
                raise ArithmeticError("Nonfinite history in the paired width comparison")
            s0, w0, s1, w1 = jax.device_get((s0, w0, s1, w1))
            verify(s0, w0, samples)
            verify(s1, w1, samples)
            sets.append(
                dict(
                    order=order,
                    seconds=times,
                    ratio=times["16"] / times["32"],
                    history_values=h0.size,
                    changed=int(different),
                    max_abs=float(residual),
                    changed_modes=int(np.count_nonzero((s0 != s1).any(-1))),
                    changed_intervals=int(np.count_nonzero((w0 != w1).any(-1))),
                    attempts=w1[..., 2].sum((0, 1), dtype=np.int64).tolist(),
                    slots16=padded(w0, 16).tolist(),
                    slots32=padded(w1, 32).tolist(),
                )
            )
            del h0, h1, results
        report["groups"].append(sets)
        del arrays
    return report
