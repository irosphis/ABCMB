"""Keep the complete ABCMB save grid with fewer dense-output requests to modax.

Only the observation grid is packed. Every call retains the original
phase endpoints, state, per-mode weights and adaptive controller.
"""

import jax
import jax.numpy as jnp
import numpy as np


def counts(boundaries, saves):
    """Count active outputs per trajectory and phase. The origin belongs to the last live phase."""
    left, right = boundaries[:-1, ..., None], boundaries[1:, ..., None]
    x = saves[None, :, None, :]
    return ((right > left) & (x >= left) & ((x < right) | (right == 0))).sum(axis=-1)


def plan(boundaries, saves, groups=2, alignment=16):
    """Use a reference only to size the fast path. The live check handles any overflow."""
    b, x = np.asarray(boundaries), np.asarray(saves)
    if (
        b.ndim != 3
        or b.shape[0] != 5
        or x.ndim != 2
        or x.shape[0] != b.shape[1]
        or type(groups) is not int
        or groups < 1
        or b.shape[2] % groups
        or type(alignment) is not int
        or alignment < 1
    ):
        raise ValueError("Use equal, descending wave groups and five phase boundaries")
    if (
        np.any(np.diff(x, axis=-1) <= 0)
        or not np.isfinite(b).all()
        or np.any(np.diff(b, axis=0) < 0)
    ):
        raise ValueError("Expected monotone saves and phase boundaries")
    n = counts(b, x)
    if not np.all(n.sum(0) == x.shape[-1]):
        raise ValueError("Reference windows do not cover every save exactly once")
    maxima = n.reshape(4, b.shape[1], groups, -1).max(axis=(1, 3))
    # Reserve the next alignment boundary for changes in the physical parameters.
    capacity = np.where(maxima, (maxima // alignment + 1) * alignment, 0)
    return tuple(tuple(map(int, v)) for v in np.minimum(capacity, x.shape[-1]))


def overflow(active, capacities):
    """Evaluate coverage from current physical switches, independently of the sizing grid."""
    b, nk, nt = active.shape
    groups = len(capacities)
    if groups < 1 or nk % groups or any(type(m) is not int or not 0 <= m <= nt for m in capacities):
        raise ValueError("Invalid observation window capacities")
    need = jnp.sum(active, axis=-1, dtype=jnp.int32).reshape(b, groups, -1).max(axis=(0, 2))
    return jnp.any(need > jnp.asarray(capacities))


def packed(evaluate, before, params, weights, lo, hi, saved, active, capacities):
    """Call an unchanged modax reader, then restore retained samples to their original indices."""
    b, nk, nt = active.shape
    fallback = overflow(active, capacities)
    span = nk // len(capacities)

    def request(start, stop, width):
        left, right = lo[:, start:stop], hi[:, start:stop]
        full = width == nt
        if full:
            middle = jnp.clip(saved, left, right)
        else:
            first = jnp.sum(saved < left, axis=-1, keepdims=True, dtype=jnp.int32)
            at = first + jnp.arange(width, dtype=jnp.int32)
            grid = jnp.take_along_axis(saved, jnp.minimum(at, nt - 1), axis=-1)
            middle = jnp.where(at < nt, jnp.minimum(grid, right), right)
        stamps = jnp.concatenate((left, middle, right), axis=-1)
        after, record, steps = evaluate(
            before[:, :, start:stop], stamps, params[:, start:stop], weights[start * b : stop * b]
        )
        # Only entries in the active mask are consumed downstream.
        if full:
            record = record[..., 1:-1, :]
        elif width == 0:
            record = jnp.zeros((*record.shape[:3], nt, record.shape[-1]), record.dtype)
        else:
            src = jnp.clip(jnp.arange(nt, dtype=jnp.int32) - first, 0, width - 1) + 1
            record = jnp.take_along_axis(record, src[None, ..., None], axis=-2)
        return after, record, steps

    def fast():
        pieces = [request(i * span, (i + 1) * span, n) for i, n in enumerate(capacities)]
        return tuple(
            jnp.concatenate(x, axis=axis)
            for x, axis in zip(zip(*pieces, strict=True), (2, 2, 1), strict=True)
        )

    return jax.lax.cond(fallback, lambda: request(0, nk, nt), fast)
