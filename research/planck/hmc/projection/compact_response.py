"""Differentiate the whole banded line-of-sight and local lensing operator.

The reference grid, the finite band and the late-time cut stay fixed.
The time shifts, source interpolation, physical k queries, moving matter
samples, primordial spectra, lensing and Planck pullback all vary.
"""

import equinox as eqx
import jax
import jax.numpy as jnp

from abcmb.utils.batching import jvp_stage, pad_directions
from . import (
    adjoint_sky,
    channels,
    compact_lens,
    compact_projector,
    lens_map,
    ray_bands,
    shared_sky,
    wave_sum,
)


def observations(ss, schedule, cache, context, pt, dpt, z, dz, dp):
    """Keep the four evolving directions separate from amplitude and tilt."""
    optics, maps = context
    lens = lens_map.LinearLens(ss, maps)

    def shift(t, b, p):
        fields, radius, _ = channels.coarse(ss, t, b, p)
        return shared_sky.shift_time(fields, radius, cache.chi, cache.measure, schedule)

    def matter(t, b, p):
        return compact_projector.potential(lens, optics.nodes, t, b, p)

    (f, s), (df, ds) = jvp_stage(jax.vmap(shift), (pt, *z), (dpt, *dz))
    active = adjoint_sky.ACTIVE
    pp, dpp = jvp_stage(
        jax.vmap(matter), (pt, *z), (pad_directions(dpt, active), pad_directions(dz[0], active), dp)
    )
    args = f, s, pp, z[1]["A_s"], z[1]["n_s"]
    tangents = df, ds, dpp, dp["A_s"], dp["n_s"]
    return args, tangents


def transfer(ss, high, cache, context):
    optics, maps = context

    def sky(f, s, pp, amp, tilt):
        weights = wave_sum.weights(ss, s, None, {"A_s": amp, "n_s": tilt}, None)
        nodes = high(cache, f, s, weights)[0]
        raw = jnp.matmul(nodes, maps.multipoles[: optics.table.shape[1]].T, precision="highest")
        phi = compact_lens.interpolate(optics, pp)
        return compact_lens.spectra(optics, raw, phi, len(ss.ells))

    return sky


def columns(sky, args, tangents):
    """Baseline with all six columns. The last two have no dynamic sources."""
    df, ds, *rest = tangents
    if len(df) != 4 or len(ds) != 4 or any(len(d) != 6 for d in rest):
        raise ValueError("Need four dynamical and two primordial response directions")
    seeds = (pad_directions(df, adjoint_sky.ACTIVE), pad_directions(ds, adjoint_sky.ACTIVE), *rest)
    return jax.vmap(lambda *t: jax.jvp(sky, args, t), out_axes=(None, 0))(*seeds)


def operator(ss, info, force=None, *, packed=False):
    """Return spectrum JVPs, or contract one smooth Planck cotangent per row."""
    if packed and force is not None:
        raise ValueError("The packed forward path returns all spectral columns")
    spec = shared_sky.Schedule(**info["schedule"])
    rule = info["time_projection"]
    if info["long_count"] or rule["rule"] != "band120":
        raise ValueError("Require the single-grid ABCMB banded endpoint")
    panels = jax.tree.map(jnp.asarray, ray_bands.plan(rule["clock"]["late_index"]))
    high = ray_bands.operator(
        ss, info["tiles"], rule["ranges"], spec, panels, unroll=False, recompute=force is not None
    )

    @eqx.filter_jit
    def apply(cache, z, dz, dp, pt, dpt, context, small, rows=None):
        if (force is None) != (rows is None) or dpt is None or small:
            raise ValueError("Supply physical response columns and rows for a pullback only")
        args, dots = observations(ss, spec, cache, context, pt, dpt, z, dz, dp)
        if packed:
            from .packed_bands import columns as packed_columns

            return packed_columns(ss, high, cache, context, args, dots)
        sky = transfer(ss, high, cache, context)
        if rows is None:
            return columns(sky, args, dots)
        return adjoint_sky.projected_force(sky, force, rows, args, dots)

    return apply
