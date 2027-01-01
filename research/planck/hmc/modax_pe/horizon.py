"""An optional short angular hierarchy before the first physical observation.

The input is already in the scaled, decreasing-k layout of evolution.py.
The matching time is independent of cosmology at fixed wavenumber. The
original initialization, UFA, fluid and RSA times remain in force.
"""

import jax.numpy as jnp
import numpy as np

from . import events
from .frozen import HORIZON_ROWS
from .groups import grouped

# Mpc^-1, a conservative radiation-era estimate of a^2 H / c.
PHASE_SCALE = 2.0e-6
LATEST = -7.5
DROPPED = tuple(i for i in range(100) if i not in HORIZON_ROWS)


def boundary(k):
    """Freeze the join in host FP32 so both adjacent steps see the same endpoint."""
    k = np.asarray(k, dtype=np.float64)
    if k.ndim != 1 or not np.all(np.isfinite(k) & (k > 0)):
        raise ValueError("Expected positive finite physical wavenumbers")
    return np.minimum(LATEST, np.log(PHASE_SCALE / k)).astype(np.float32).astype(np.float64)


def start_interval(opts, reader, tab, upstream, constants, k, join, y, times, cut, saves, weights):
    """Advance one interval and reconstruct the full state at a fixed time.

    Both the restart control and the reduced method make exactly one
    extra solver call. Neither requests any of the 500 observing times.
    """
    start, ufa = times[:2]
    x = jnp.broadcast_to(join, start[0].shape)
    phase = k * events.sample(tab, x, opts.rate)[..., 0]
    valid = (start[0] < x) & (x < ufa[0]) & (x < saves[0, :, :1])
    valid &= (phase > 0.0) & (phase <= 1.0)
    before = events.translate(y, k, start, tab, opts.rate, 0, -1.0)
    tag = "horizon" if opts.horizon == "short" else "early"
    if tag == "horizon":
        # Preserve true zero initial moments and fixed-time tangents.
        valid &= jnp.all(before[..., np.asarray(DROPPED)] == 0.0, axis=(0, 3))
    marker = jnp.zeros_like(start).at[0].set(x)
    # Keep invalid trajectories bounded even before the outer rejection check.
    grid = jnp.stack((start[0], jnp.maximum(start[0], x)), -1)
    parameters = jnp.stack((jnp.broadcast_to(k, x.shape), jnp.zeros_like(x), cut[0]), -1)
    after, _, work = grouped(
        reader,
        upstream,
        before,
        grid,
        parameters,
        weights,
        constants=constants,
        limit=opts.max_directions_per_thread,
        phase=tag,
        time_axis=opts.time_axis,
        split_quotients=opts.split_quotients,
        stage_loop=opts.stage_loop,
        fused=opts.fused,
        lu=opts.lu,
        tighten=opts.tighten,
        max_steps=opts.max_steps,
        window_control=opts.window_control,
        passive_tau=opts.passive_tau,
        directed_control=opts.directed_control,
        storage_control=opts.storage_control,
    )
    valid &= jnp.all(jnp.isfinite(after), axis=(0, 3))
    valid &= (work[..., 2] > 0) & (work[..., 2] < opts.max_steps)
    if opts.window_control:
        valid &= (work[..., 5] > 0) & (work[..., 5] < opts.max_steps)
    return after, (marker, *times[1:]), work, valid
