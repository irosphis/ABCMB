"""Full-resolution research path with a reusable radial table and ABCMB lensing."""

import equinox as eqx
from interpax import CubicSpline
import jax
import jax.numpy as jnp
import numpy as np

from abcmb.utils import bessel
from abcmb.utils.batching import jvp_stage, pad_directions
from projection.operator_table import radial_grid, transform


def projector(ss, block=32, stream=False, split=False, low=0, taper=False):
    """Build once per reference grid. Pass the large table as a dynamic argument."""
    if not ss.use_bessel_tables or block < 1 or ss.k_axis_transfer.size % block:
        raise ValueError("A tabulated grid with a whole number of k blocks is required")

    wave_blocks = ss.k_axis_transfer.reshape(-1, block)

    def slab(ks, ref, dtype):
        raw = radial_grid(ss.lensing_ells_indices, ks, ref)
        return raw.transpose(1, 2, 0, 3).astype(dtype)

    @eqx.filter_jit
    def build(z, pt, dtype):
        _, ah, tau, weights, tau0 = jax.vmap(ss._transfer_sources)(pt, *z)
        ref, measure = tau0[0] - tau[0], weights[0] / ah[0]

        if stream:
            table = jnp.zeros((), dtype=dtype)
        else:
            table = jax.lax.map(lambda ks: slab(ks, ref, dtype), wave_blocks)
        return jax.tree.map(jax.lax.stop_gradient, (ref, measure, table))

    def lens(raw, table, bg, p):
        nodes = bessel.table_ells(ss.lensing_ells_indices)
        smooth = jax.vmap(lambda c: CubicSpline(nodes, c, check=False)(ss.lensing_ells))(raw)
        tt, te, ee, _, bb = ss.lensed_Cls(ss.lensing_ells, *smooth, table, bg, p)
        cls = jnp.stack([c[ss.ells - 2] for c in (tt, ee, bb, te)])
        return jnp.pad(cls, ((0, 0), (2, 0))) * (2.7255e6)**2

    def unlensed(grid, pt, bg, p):
        ref, measure, table = grid
        channels, ah, tau, w, tau0 = jax.vmap(ss._transfer_sources)(pt, bg, p)

        def resample(fields, chi, physical_weights):
            return transform(fields, chi, ss.k_axis_transfer, ref, measure, physical_weights, low, taper)

        source, k = jax.vmap(resample)(jnp.stack(channels, axis=1), tau0[:, None] - tau, w / ah)
        # Keep the table in its original layout. Each k and each channel
        # defines one small matrix multiplication across all cosmologies.
        fields = source.reshape(len(k), 4, -1, block, ref.size).transpose(2, 1, 3, 0, 4)

        def multiply(pair):
            data, field = pair
            tile = slab(data, ref, table.dtype) if stream else data
            return jnp.einsum("cklt,ckbt->bclk", tile, field.astype(tile.dtype),
                              precision=jax.lax.Precision.HIGHEST)

        blocks = wave_blocks if stream else table
        values = jax.lax.map(multiply, (blocks, fields)).transpose(1, 2, 3, 0, 4)
        values = values.reshape(len(k), 4, -1, k.shape[1]).astype(k.dtype)
        t, e = values[:, :3].sum(axis=1), values[:, 3]
        power = 4 * jnp.pi * p["A_s"][:, None] * (k / ss.k_pivot)**(p["n_s"][:, None]-1.) / k
        integrand = jnp.stack((t*t, t*e, e*e), axis=1) * power[:, None, None, :]
        return jnp.trapezoid(integrand, k[:, None, None, :], axis=-1)

    def lensed(raw, pt, bg, p):
        return jax.vmap(lens)(raw, pt, bg, p)

    @eqx.filter_jit
    def project(grid, z, dz, dp, pt, dpt):
        active = np.array([True] * 4 + [False] * 2)
        tangent = None if dz is None else (pad_directions(dpt, active), pad_directions(dz[0], active), dp)
        # Do not differentiate the fiducial grid or allocate even a zero
        # tangent for its table. The moving source grid is differentiated.
        def evaluate(table, bg, params):
            raw = unlensed(grid, table, bg, params)
            return lensed(raw, table, bg, params)
        return jvp_stage(evaluate, (pt, *z), tangent)

    if split:
        return build, project, eqx.filter_jit(unlensed), eqx.filter_jit(lensed)
    return build, project
