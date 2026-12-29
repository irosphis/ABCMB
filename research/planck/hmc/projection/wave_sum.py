"""Reduce each transfer tile before storing the next. Keep trapezoid joins exact."""

import jax
import jax.numpy as jnp

from .long_waves import blue


def widths(k):
    """Node coefficients of the full nonuniform trapezoid, including both endpoints."""
    if k.ndim != 1 or len(k) < 2:
        raise ValueError("Need at least two wavenumbers")
    h = jnp.diff(k) * 0.5
    return jnp.pad(h, (1, 0)) + jnp.pad(h, (0, 1))


def weights(ss, scales, ds, p, dp, native_size=0, *, tail=False):
    """One small wave vector per row and seed, including motion of the blue window."""
    k = ss.k_axis_transfer
    if (native_size and not 2 <= native_size <= len(k)) or (tail and not native_size):
        raise ValueError("Invalid native tail")
    if (ds is None) != (dp is None):
        raise ValueError("Supply both physical and time-scale directions or neither")
    if scales.ndim != 1 or p["A_s"].shape != scales.shape or p["n_s"].shape != scales.shape:
        raise ValueError("Expected one primordial pair per scale")

    def one(s, amp, tilt):
        if tail:
            q = k[:native_size]
            window = 1 - blue(q, q[-1])
        elif native_size:
            q = k / s
            window = blue(q, k[native_size - 1])
        else:
            q = k
            window = 1.0
            amp = amp * s ** (1 - tilt)
        power = 4 * jnp.pi * amp * (q / ss.k_pivot) ** (tilt - 1) / q
        return widths(q) * (power * window)

    params = scales, p["A_s"], p["n_s"]
    build = jax.vmap(one)
    if ds is None:
        return build(*params)[None]
    n = len(ds)
    if (
        n not in (1, 4)
        or ds.shape != (n, *scales.shape)
        or dp["A_s"].shape != (n + 2, *scales.shape)
        or dp["n_s"].shape != (n + 2, *scales.shape)
    ):
        raise ValueError("Expected one or four moving directions, then amplitude and tilt")
    seeds = jnp.pad(ds, ((0, 2), (0, 0))), dp["A_s"], dp["n_s"]
    value, directions = jax.vmap(lambda *v: jax.jvp(build, params, v), out_axes=(None, 0))(*seeds)
    return jnp.concatenate((value[None], directions))


def integrate(tr, w):
    """Contract TT, TE, EE on a tile. The two primordial seeds have no transfer arrays."""
    if (
        tr.ndim != 5
        or tr.shape[2] != 2
        or w.ndim != 3
        or w.shape[1:] != (tr.shape[1], tr.shape[-1])
    ):
        raise ValueError("Inconsistent weight and transfer grids")
    if (len(tr), len(w)) not in ((1, 1), (2, 4), (5, 7)):
        raise ValueError("Use values or one or four dynamic directions plus two primordial seeds")
    t, e = tr[0, :, 0], tr[0, :, 1]
    base = jnp.stack((t * t, t * e, e * e), axis=1)
    terms = jnp.einsum("bclk,dbk->dbcl", base, w, precision="highest")
    if len(tr) == 1:
        return terms
    dt, de = tr[1:, :, 0], tr[1:, :, 1]
    tw, ew = t * w[0, :, None, :], e * w[0, :, None, :]
    delta = jnp.stack(
        (
            2 * jnp.sum(tw * dt, axis=-1),
            jnp.sum(tw * de + ew * dt, axis=-1),
            2 * jnp.sum(ew * de, axis=-1),
        ),
        axis=2,
    )
    return jnp.concatenate((terms[:1], terms[1:-2] + delta, terms[-2:]))


def reduce_tiles(tile, w, n):
    """Keep only three angular spectra and their derivatives after each switch branch."""
    if n <= 0 or w.shape[-1] % n:
        raise ValueError("Use a whole number of equal transfer tiles")
    width = w.shape[-1] // n

    def one(i):
        panel = jax.lax.dynamic_slice_in_dim(w, i * width, width, axis=-1)
        return integrate(tile(i), panel)

    parts = jax.lax.map(jax.checkpoint(one, prevent_cse=False), jnp.arange(n))
    return jnp.sum(parts, axis=0)


def add_native(raw, partial, w):
    small = integrate(partial, w)
    if small.shape[:-1] != raw.shape[:-1] or small.shape[-1] > raw.shape[-1]:
        raise ValueError("Native multipoles must be a prefix")
    return raw.at[..., : small.shape[-1]].add(small)
