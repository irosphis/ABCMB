"""Four physical transfer derivatives and six power derivatives on the banded grid."""

import jax
import jax.numpy as jnp

from . import compact_lens, shared_sky, time_panels, wave_sum


def transfer(table, k, matrix, waves, fields, scales, dscales, order, pol, norm, chi):
    """Reuse each interpolation matrix for all four physical columns.

    The first row of fields is the primal. The others are derivatives at
    the moving physical times. Only the wavelength interpolation still
    needs the scalar displacement correction from dscales.
    """
    if (
        fields.ndim != 5
        or fields.shape[:3] != (5, len(scales), 4)
        or fields.shape[-1] != matrix.shape[1]
        or dscales.shape != (4, len(scales))
        or fields.dtype != jnp.float64
        or scales.dtype != jnp.float64
        or dscales.dtype != jnp.float64
    ):
        raise ValueError("Expected four FP64 source and scale derivatives per cosmology")
    block = shared_sky.refine(
        k, matrix, waves, fields, scales, dscales, order, product_dtype=jnp.float32
    )
    cols, batch, _, nk, nt = block.shape
    a, v, c, p = block.transpose(2, 3, 0, 1, 4).reshape(4, nk, cols * batch, nt)
    if chi is not None:
        if table.shape != (nk, len(norm), 3, nt) or len(chi) != nt:
            raise ValueError("Inconsistent full time support")
        raw = shared_sky.three_channels(
            table, a + v, c, p, jnp.asarray(pol, p.dtype), norm, waves, chi, jnp.float64
        )
        out = raw.transpose(3, 0, 2, 1)
    else:
        t, e = table
        if t.shape != (nk, len(norm), 3, nt) or e.shape != (nk, len(norm), nt):
            raise ValueError("Inconsistent projected time support")
        out = time_panels.contract(
            table, waves, (a + v).swapaxes(0, 1), c.swapaxes(0, 1),
            p.swapaxes(0, 1), pol, norm,
        )[0]
    return out.reshape(cols, batch, 2, len(norm), nk)


def columns(ss, high, cache, context, args, dots):
    """Retain all primordial contributions to both primary power and lensing."""
    f, s, pp, amp, tilt = args
    df, ds, dpp, da, dn = dots
    if df.shape != (4, *f.shape) or ds.shape != (4, *s.shape) or dpp.shape != (6, *pp.shape):
        raise ValueError("Require four source directions and all six potential directions")
    w = wave_sum.weights(ss, s, ds, {"A_s": amp, "n_s": tilt}, {"A_s": da, "n_s": dn})
    nodes = high(cache, jnp.concatenate((f[None], df)), s, w, ds)
    if nodes.shape[:3] != (7, len(s), 3):
        raise ValueError("Require one primal and six primary power columns")
    optics, maps = context

    def finish(primary, potential):
        raw = jnp.matmul(primary, maps.multipoles[: optics.table.shape[1]].T, precision="highest")
        phi = compact_lens.interpolate(optics, potential)
        return compact_lens.spectra(optics, raw, phi, len(ss.ells))

    def apply(dprimary, dpotential):
        return jax.jvp(finish, (nodes[0], pp), (dprimary, dpotential))

    return jax.vmap(apply, out_axes=(None, 0))(nodes[1:], dpp)
