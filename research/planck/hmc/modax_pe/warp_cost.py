"""Replay the same encoded starts through one or two FP64 physical launches."""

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


def compare(starts, prepare, wide, narrow, samples):
    """Pay for the host history once per distinct group. Exclude it from both timings."""
    if starts.shape not in ((32, 6), (64, 6)):
        raise ValueError("Expected one or two complete groups of cosmologies")
    control = two_calls(narrow, counters=True)

    def halves(*physical):
        return control(*physical, None)

    calls = {"16": jax.jit(halves), "32": jax.jit(wide)}
    report = dict(first={}, groups=[])
    for i, group in enumerate(starts.reshape(-1, 32, 6)):
        arrays = jax.block_until_ready(prepare(group)[0])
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
