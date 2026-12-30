"""Detect exactly homogeneous optical-depth tangent problems before an anchored solve."""

import jax.numpy as jnp
import numpy as np


def eligible(table, initial, constants, times):
    """Per-row zero test at fixed time, including frozen inputs and Hermite slopes.

    The other three physical parameters passed to the interval reader are k,
    the interval tag and a fixed branch value. Their tangent entries are zero
    by construction. Check all six remaining parameters here.
    """
    if initial.ndim != 4 or initial.shape[0] != 5:
        raise ValueError("Require the physical value and four evolution directions")
    _, batch, modes, _ = initial.shape
    if (
        constants.shape != (5, batch, 6)
        or table.ndim != 4
        or table.shape[0] != batch
        or table.shape[2:] != (5, 17)
        or table.shape[1] < 3
        or times.ndim != 3
        or times.shape[:2] != (batch, modes)
        or times.shape[-1] < 2
    ):
        raise ValueError("Expected compact fixed-knot histories and a time row per mode")
    knots = table[:, :, 0, 0]
    valid = jnp.all(jnp.isfinite(knots), axis=1) & jnp.all(jnp.diff(knots) > 0, axis=1)
    # The compact reader shares a fixed grid. Column zero of every
    # direction holds the independent coordinate, not a rate.
    valid &= jnp.all(table[:, :, 4, 0] == knots, axis=1)
    valid &= jnp.all(constants[4] == 0, axis=1)
    # Locate the first nonzero value OR slope once per cosmology.
    # The first affected Hermite cell starts one knot earlier. Retain
    # another full cell as a guard for device time rounding.
    active = jnp.any(table[:, :, 4, 1:] != 0, axis=-1)
    first = jnp.argmax(active, axis=1)
    safe = knots[jnp.arange(batch), jnp.maximum(first - 2, 0)]
    start, stop = times[..., 0], times[..., -1]
    before = ~jnp.any(active, axis=1)[:, None] | (stop < safe[:, None])
    valid_time = (start >= knots[:, :1]) & (stop <= knots[:, -1:]) & (stop > start)
    return valid[:, None] & valid_time & before & jnp.all(initial[4] == 0, axis=-1)


def order(count, separate):
    """Anchor first and active siblings next, with a contiguous trailing tau cohort."""
    if count <= 0 or count % 4:
        raise ValueError("Each Fourier mode needs four copies")
    rows = np.arange(count, dtype=np.int32).reshape(-1, 4)
    if separate:
        return np.concatenate((rows[:, 0], rows[:, 1:3].ravel(), rows[:, 3]))
    return np.concatenate((rows[:, 0], rows[:, 1:].ravel()))


def shorten(times, idle):
    """A zero-duration row skips the modax stepping loop without changing static shapes."""
    batch, modes = idle.shape
    if times.shape[:2] != (4 * batch, modes):
        raise ValueError("Group the four physical copies within each cosmology")
    tau = times[3::4]
    return times.at[3::4].set(jnp.where(idle[..., None], tau[..., :1], tau))


def check(primals, histories, steps, end_tau, saved_tau, idle):
    """Require exact zero data from omitted rows and equality of all live duplicates."""
    if steps.shape[1] != 4 or steps.shape[-1] != 3:
        raise ValueError("Expected four copies and three step counters")
    same = jnp.all(steps[:, 1:] == steps[:, 1:2], axis=-1)
    same &= jnp.all(primals[:, 1:] == primals[:, 1:2], axis=-1)
    same &= jnp.all(histories[:, 1:] == histories[:, 1:2], axis=(-1, -2))
    zero = jnp.all(steps[:, 3] == 0, axis=-1)
    zero &= jnp.all(end_tau == 0, axis=-1) & jnp.all(saved_tau == 0, axis=(-1, -2))
    return same[:, 0] & same[:, 1] & jnp.where(idle, zero, same[:, 2])
