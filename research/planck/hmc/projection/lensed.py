"""Full-resolution research path with a reusable radial table and ABCMB lensing."""

import equinox as eqx
from interpax import CubicSpline
import jax
import jax.numpy as jnp
import numpy as np

from abcmb.utils import bessel
from abcmb.utils.batching import jvp_stage, pad_directions
if __package__:
    from .operator_table import radial_grid, transform
else:
    from operator_table import radial_grid, transform


@eqx.filter_jit
def build_part(indices, waves, ref, dtype):
    """Materialize only one group of consecutive wave tiles."""
    def make(ks):
        return radial_grid(indices, ks, ref).transpose(1, 2, 0, 3).astype(dtype)
    return jax.lax.map(make, waves)


def build_cache(indices, waves, ref, dtype, parts):
    """Limit allocation size and outstanding temporary buffers at setup."""
    if parts < 1 or len(waves) % parts:
        raise ValueError("The number of parts must divide the number of wave tiles")
    groups = waves.reshape(parts, -1, waves.shape[-1])
    return tuple(jax.block_until_ready(build_part(indices, group, ref, dtype)) for group in groups)


def table_bytes(grid):
    return sum(a.nbytes for a in jax.tree.leaves(grid[-1]) if a.ndim)


def projector(ss, block=32, stream=False, split=False, low=0, taper=False, parts=1):
    """Build once per reference grid. Pass the large table as a dynamic argument."""
    if not ss.use_bessel_tables or block < 1 or ss.k_axis_transfer.size % block:
        raise ValueError("A tabulated grid with a whole number of k blocks is required")

    wave_blocks = ss.k_axis_transfer.reshape(-1, block)

    def slab(ks, ref, dtype):
        raw = radial_grid(ss.lensing_ells_indices, ks, ref)
        return raw.transpose(1, 2, 0, 3).astype(dtype)

    @eqx.filter_jit
    def reference(z, pt):
        _, ah, tau, weights, tau0 = jax.vmap(ss._transfer_sources)(pt, *z)
        return tau0[0] - tau[0], weights[0] / ah[0]

    def build(z, pt, dtype):
        ref, measure = reference(z, pt)

        if stream:
            table = jnp.zeros((), dtype=dtype)
        else:
            table = build_cache(ss.lensing_ells_indices, wave_blocks, ref, dtype, parts)
        return jax.tree.map(jax.lax.stop_gradient, (ref, measure, table))

    def lens(raw, table, bg, p, angular):
        if angular is not None:
            from research.planck.hmc.projection.angular import from_nodes
            tt, te, ee, _, bb = from_nodes(ss, angular, raw, table, bg, p)
            return jnp.pad(jnp.stack((tt, ee, bb, te)), ((0, 0), (2, 0))) * (2.7255e6)**2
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

        if stream:
            values = jax.lax.map(multiply, (wave_blocks, fields))
        else:
            # Concatenate projected outputs only. Joining the source tables
            # would restore a multi-GiB temporary in the compiled program.
            chunks = jnp.split(fields, len(table), axis=0)
            values = jnp.concatenate([jax.lax.map(multiply, (part, chunk))
                                      for part, chunk in zip(table, chunks, strict=True)])
        values = values.transpose(1, 2, 3, 0, 4)
        values = values.reshape(len(k), 4, -1, k.shape[1]).astype(k.dtype)
        t, e = values[:, :3].sum(axis=1), values[:, 3]
        power = 4 * jnp.pi * p["A_s"][:, None] * (k / ss.k_pivot)**(p["n_s"][:, None]-1.) / k
        integrand = jnp.stack((t*t, t*e, e*e), axis=1) * power[:, None, None, :]
        return jnp.trapezoid(integrand, k[:, None, None, :], axis=-1)

    def lensed(raw, pt, bg, p, angular=None):
        return jax.vmap(lens, in_axes=(0, 0, 0, 0, None))(raw, pt, bg, p, angular)

    @eqx.filter_jit
    def project(grid, z, dz, dp, pt, dpt, angular=None):
        active = np.array([True] * 4 + [False] * 2)
        tangent = None if dz is None else (pad_directions(dpt, active), pad_directions(dz[0], active), dp)
        # Do not differentiate the fiducial grid or allocate even a zero
        # tangent for its table. The moving source grid is differentiated.
        def evaluate(table, bg, params):
            raw = unlensed(grid, table, bg, params)
            return lensed(raw, table, bg, params, angular)
        return jvp_stage(evaluate, (pt, *z), tangent)

    if split:
        return build, project, eqx.filter_jit(unlensed), eqx.filter_jit(lensed)
    return build, project
