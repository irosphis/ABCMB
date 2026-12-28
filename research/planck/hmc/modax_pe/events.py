"""Continuous sensitivities at moving boundaries in the ABCMB scalar system.

Column zero is the value. Other columns are derivatives along cosmological
directions at fixed k. Inside a segment modax integrates at fixed ln(a).
At a boundary use the derivative of the physical trajectory at its moving
endpoint. The initial state of the next segment is that same moving value.
"""

import jax
import jax.numpy as jnp
import numpy as np

from .hierarchy import KEEP, PATTERN, N, rhs

# Reconstruct the derivative of each saved field without the whole hierarchy.
READ = tuple(sorted(set(KEEP) | set(np.flatnonzero(PATTERN[list(KEEP)].any(axis=0)).tolist())))
SELECT = tuple(READ.index(j) for j in KEEP)


def nodes(table, rate):
    """One Hermite table per cosmology, shared by all k and all segments.

    Produce the modax block node layout (time, values, slopes) for each
    column. Input tangents come from ABCMB at the same fixed log-grid knots.
    """
    if table.ndim != 4 or table.shape[-1] != 64 or table.shape[-2] < 20 * rate + 7:
        raise ValueError("Incompatible ABCMB background layout")
    return hermite_nodes(table[..., :60], rate)


def hermite_nodes(z, rate):
    d = (
        -z[..., :-6, :]
        + 9 * z[..., 1:-5, :]
        - 45 * z[..., 2:-4, :]
        + 45 * z[..., 4:-2, :]
        - 9 * z[..., 5:-1, :]
        + z[..., 6:, :]
    ) * (rate / 60.0)
    t = jnp.arange(d.shape[-2], dtype=z.dtype) / rate - 20.0
    time = jnp.broadcast_to(t[None, None, :, None], d.shape[:-1] + (1,))
    return jnp.concatenate((time, z[..., 3:-3, :], d), -1).transpose(1, 2, 0, 3)


def sample(tab, t, rate):
    """Interpolate the primal coefficients at one or more times per cosmology."""
    j = jnp.clip(jnp.floor((t + 20.0) * rate).astype(jnp.int32), 0, tab.shape[1] - 2)
    b = jnp.arange(tab.shape[0])[:, None]
    lo, hi = tab[b, j, 0], tab[b, j + 1, 0]
    s = (t - lo[..., 0]) * rate
    s = s[..., None]
    h = s * s * (3.0 - 2.0 * s)
    return (
        lo[..., 1:61] * (1.0 - h)
        + hi[..., 1:61] * h
        + s * (s - 1.0) * ((s - 1.0) * lo[..., 61:] + s * hi[..., 61:]) / rate
    )


def crossing(tab, k, threshold, rate):
    """Find k tau = threshold and differentiate that same Hermite polynomial."""
    end = rate * 20
    tau = tab[:, : end + 1, 0, 1]
    target = threshold / k[None]
    active = target < tau[:, -1:]
    j = jax.vmap(lambda row: jnp.searchsorted(row, target[0], side="right"))(tau)
    j = jnp.clip(j - 1, 0, end - 1)
    b = jnp.arange(tab.shape[0])[:, None]
    a, c = tab[b, j], tab[b, j + 1]
    u, v = a[..., 1], c[..., 1]
    slope_index = tab.shape[-1] // 2 + 1
    du, dv = a[..., slope_index] / rate, c[..., slope_index] / rate

    def hermite(x):
        s = x[..., None]
        h = s * s * (3.0 - 2.0 * s)
        value = u + (v - u) * h + s * (s - 1.0) * ((s - 1.0) * du + s * dv)
        slope = (
            6.0 * s * (1.0 - s) * (v - u)
            + (3.0 * s * s - 4.0 * s + 1.0) * du
            + s * (3.0 * s - 2.0) * dv
        )
        return value, slope[..., 0]

    root = jnp.clip((target - u[..., 0]) / (v[..., 0] - u[..., 0]), 0.0, 1.0)
    for _ in range(2):
        y, dy = hermite(root)
        root = jnp.clip(root + (target - y[..., 0]) / dy, 0.0, 1.0)
    y, dy = hermite(root)
    dt = -y[..., 1:] / (rate * dy[..., None])
    value = ((j + root) / rate - 20.0)[..., None]
    return jnp.moveaxis(jnp.where(active[..., None], jnp.concatenate((value, dt), -1), 0.0), -1, 0)


def boundaries(tab, k, start, cut, rate):
    """RSA follows the original first hit on a 5000-point grid, piecewise constant."""
    ufa = crossing(tab, k, 30.0, rate)
    fluid = crossing(tab, k, 31.0, rate)
    zero = jnp.zeros_like(start)
    rsa = zero.at[0].set(jnp.minimum(cut[0], 0.0))
    valid = (
        (start[0] >= -20.0)
        & (start[0] < ufa[0])
        & (ufa[0] <= fluid[0])
        & (fluid[0] <= rsa[0])
        & jnp.isfinite(cut[0])
        & (cut[0] >= -10.0)
        & jnp.all(cut[1:] == 0.0, axis=0)
    )
    return (start, ufa, fluid, rsa, zero), valid


def field(y, k, u, phase, columns=None):
    """Evaluate the relevant rows with a fixed physical regime and broadcasted fields."""
    values = rhs(tuple(jnp.moveaxis(y, -1, 0)), 0.0, (k, phase, 0.0), tuple(jnp.moveaxis(u, -1, 0)))
    return jnp.stack(
        [
            jnp.broadcast_to(values[i], y.shape[:-1])
            for i in (range(N) if columns is None else columns)
        ],
        -1,
    )


def translate(y, k, boundary, tab, rate, phase, sign):
    """Add (+) or remove (-) the endpoint motion f dt from the sensitivity."""
    if y.shape[0] == 1:
        return y
    u = sample(tab, boundary[0], rate)
    flow = field(y[0], k[None], u, phase)
    adjusted = y[1:] + sign * boundary[1:, ..., None] * flow[None]
    return jnp.concatenate((y[:1], adjusted), 0)


def moving_saves(history, k, u, times, phase):
    """Recover 25 moving outputs from the compact set read by their RHS."""
    if history.shape[0] == 1:
        return history
    # Only form the required rows. Missing physical states cannot contribute
    # because READ is the union of all structural dependencies of KEEP.
    lookup = dict(zip(READ, jnp.moveaxis(history[0], -1, 0), strict=True))
    y = tuple(lookup.get(i, 0.0) for i in range(N))
    slopes = rhs(y, 0.0, (k[None, :, None], phase, 0.0), tuple(jnp.moveaxis(u[:, None], -1, 0)))
    shape = history.shape[1:-1]
    f = jnp.stack([jnp.broadcast_to(slopes[i], shape) for i in KEEP], -1)
    out = history[..., jnp.array(SELECT)]
    delta = out[1:] + f[None] * times[1:, :, None, :, None]
    return jnp.concatenate((out[:1], delta), 0)
