"""Propagate one Planck cotangent through the shared line-of-sight and lensing maps.

Keep the four physical forward directions in the ODE and on the native
long-wave branch. The other two parameters only enter at projection.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from abcmb.utils.batching import jvp_stage, pad_directions

from . import angular, channels, lens_map, long_waves, shared_sky

ACTIVE = np.array([True] * 4 + [False] * 2)


def contract(directions, bars):
    """Return one gradient per row. Keep the cosmology axis out of the reduction."""
    if len(directions) != len(bars) or not directions:
        raise ValueError("Each physical field needs its own cotangent")
    gradient = None
    for dx, bar in zip(directions, bars, strict=True):
        if dx.shape[1:] != bar.shape or dx.shape[0] not in (4, 6):
            raise ValueError("Expected four early or six total physical directions")
        n = dx.shape[0]
        dot = jnp.einsum("db...,b...->bd", dx, bar, precision="highest")
        if gradient is None:
            gradient = jnp.zeros((len(bar), 6), dtype=dot.dtype)
        if gradient.shape[0] != len(bar):
            raise ValueError("Mismatched cosmology batches")
        gradient = gradient.at[:, :n].add(dot)
    return gradient


def projected_force(sky, force, rows, primal, directions):
    """Compose a scalar score pullback with independent forward sensitivities."""
    spectra, backward = jax.vjp(sky, *primal)
    terms, gx, gc = force(rows, spectra)
    grad = gx.at[:, :6].add(contract(directions, backward(gc)))
    return spectra, terms, grad


def build(ss, blocks, schedule, native, force):
    """Build the optical stage. Cache entries are static with respect to the parameters."""

    def coarse(t, b, p, chi, measure):
        fields, radius, _ = channels.coarse(ss, t, b, p)
        return shared_sky.shift_time(fields, radius, chi, measure, schedule)

    @eqx.filter_jit
    def apply(cache, z, dz, dp, pt, dpt, context, small, rows):
        geom, maps = context

        def shift(t, b, p):
            return jax.vmap(coarse, in_axes=(0, 0, 0, None, None))(
                t, b, p, cache.chi, cache.measure
            )

        (fields, scale), (df, ds) = jvp_stage(shift, (pt, *z), (dpt, *dz))
        exact = native(small, z, dz, pt, dpt)

        # Use the original moving Limber integral and preserve all six
        # physical derivatives of its amplitude and primordial tilt.
        lens = lens_map.LinearLens(ss, maps)

        def matter(t, b, p):
            pp = lens_map.potential(lens, ss.lensing_ells, t, b, p, bounded=schedule.bounded)
            return pp, p["A_s"], p["n_s"]

        if schedule.limber_moments:
            from . import primordial

            pp, dpp = primordial.columns(ss, maps, pt, z, dpt, dz, dp, bounded=schedule.bounded)
            amplitude, tilt = z[1]["A_s"], z[1]["n_s"]
            matter_dots = dpp, dp["A_s"], dp["n_s"]
        else:
            (pp, amplitude, tilt), matter_dots = jvp_stage(
                jax.vmap(matter),
                (pt, *z),
                (pad_directions(dpt, ACTIVE), pad_directions(dz[0], ACTIVE), dp),
            )

        def one(transfer, low, ratio, potential, amp, index):
            raw = long_waves.nodes(ss, transfer, low, ratio, {"A_s": amp, "n_s": index})
            smooth = jnp.matmul(raw, maps.multipoles.T, precision="highest")
            tt, te, ee, _, bb = angular.correlate(geom, smooth, potential, len(ss.ells))
            scaled = jnp.stack((tt, ee, bb, te))[:, ss.ells - 2]
            return jnp.pad(scaled, ((0, 0), (2, 0))) * (2.7255e6) ** 2

        def sky(f, s, low, potential, amp, index):
            transfer = shared_sky.apply(ss, cache, blocks, schedule, f[None], s, None)[0]
            return jax.vmap(one)(transfer, low, s, potential, amp, index)

        primal = fields, scale, exact[0], pp, amplitude, tilt
        tangents = df, ds, exact[1:], *matter_dots
        return projected_force(sky, force, rows, primal, tangents)

    return apply
