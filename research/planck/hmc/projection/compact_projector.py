"""Experimental value-only optical projections with a shared ABCMB LOS.

The four-way replay isolates the angular window, L sampling, and direct
interpolation of the density at Limber queries. None of these changes
the perturbation equations or the native moving-grid fallback.
"""

import jax
import jax.numpy as jnp
import numpy as np

from . import (
    common_grid,
    compact_lens,
    factored_limber,
    lens_map,
    limber_sweep,
    long_waves,
    moving_angles,
    shared_sky,
    time_panels,
)

OPTIONS = ("angle32", "sparse", "local")


def density_on_rays(k, delta, q, n):
    """Interpolate delta/k² at (time, ray) queries, never on the 2000-point grid.

    Use the four bracketing nodes in log k, with one-sided stencils at
    both edges. A log-linear matter-only continuation and a clamped
    low-k boundary match the two out-of-range conventions of ABCMB.
    """
    if (
        n < 4
        or n >= len(k)
        or delta.shape != (len(q), len(k))
        or q.ndim != 2
        or any(x.dtype != jnp.float64 for x in (k, delta, q))
    ):
        raise ValueError("Need FP64 fields on a shared CMB grid plus a matter tail")
    x = jnp.log(k)
    logq = jnp.log(q)
    clipped = jnp.clip(logq, x[0], x[n - 1])
    start = jnp.clip(jnp.searchsorted(x[:n], clipped, side="right") - 2, 0, n - 4)
    t = jnp.arange(len(q))[:, None]
    # Neville's scheme avoids divisions by distance to a sampled node.
    v = [delta[t, start + i] / k[start + i] ** 2 for i in range(4)]
    sites = [x[start + i] for i in range(4)]
    for d in range(1, 4):
        v = [
            v[i] + (v[i + 1] - v[i]) * ((clipped - sites[i]) / (sites[i + d] - sites[i]))
            for i in range(4 - d)
        ]
    inside = v[0] * (jnp.clip(q, k[0], k[n - 1]) / q) ** 2
    high = jnp.log(jnp.abs(delta[:, n - 1 :]))
    above = jax.vmap(lambda r, y: jnp.interp(r, x[n - 1 :], y))(logq, high)
    return jnp.where(q <= k[n - 1], inside, jnp.exp(above - 2 * logq))


def potential(lens, ells, pt, bg, params):
    """Integrate all original times on a sparse L grid, in FP64 and JAX."""
    (chi, weight, density), norm = factored_limber.history(lens, ells, pt, bg, params)
    rays = (ells[None, :] + 0.5) / chi[:, None]
    scaled = density_on_rays(pt.k, density, rays, lens.n)
    valid = jnp.all((chi > 0) & jnp.isfinite(chi)) & (pt.k[0] > 0) & jnp.all(jnp.diff(pt.k) > 0)
    return jnp.where(valid, norm * jnp.sum(weight[:, None] * scaled**2, axis=0), jnp.nan)


def angles(ss, mode):
    if mode not in OPTIONS or len(ss.ells) > compact_lens.LMAX - 1:
        raise ValueError("Unsupported compact lens profile or output range")
    local = mode == "local"
    sparse = mode != "angle32"
    sweep = None if local else limber_sweep.make_call(1)

    def apply(context, primals, tangent):
        if tangent is not None:
            raise ValueError("Use a physical endpoint without explicit tangent columns")
        optics, maps = context
        nodes, pt, bg, params = primals
        n = optics.table.shape[1]
        raw = jnp.matmul(nodes, maps.multipoles[:n].T, precision="highest")
        if local:
            lens = lens_map.LinearLens(ss, maps)
            pp = jax.vmap(lambda t, b, p: potential(lens, optics.nodes, t, b, p))(pt, bg, params)
        else:

            def integral(inputs):
                t, b, p = inputs
                return limber_sweep.evaluate(
                    ss, maps, t, (b, p), sweep, multipoles=optics.nodes if sparse else None
                )[0]

            pp = moving_angles.chunks(integral, 2, (pt, bg, params))
        phi = compact_lens.interpolate(optics, pp) if sparse else pp[:, :n]
        return compact_lens.spectra(optics, raw, phi, len(ss.ells)), None

    return apply


def make(ss, cache, info, mode, *, native=True):
    """Bind the very same transfer and quadrature as the 224-column control."""
    blocks = info["tiles"]
    spec = shared_sky.Schedule(**info["schedule"])
    plan = jax.tree.map(jnp.asarray, time_panels.plan())
    high = time_panels.operator(ss, blocks, spec)

    def apply(table, fields, scales, weights):
        return high(table, plan, fields, scales, weights)

    low = None
    if native:
        _, low = long_waves.make(ss, cache.chi, spec, width=info["long_count"])
    return common_grid.projector(
        ss, blocks, spec, low, angles(ss, mode), lens_width=None, high_wave=apply
    )


def metadata():
    k = compact_lens.knots()
    mu, _ = compact_lens.quadrature()
    n = compact_lens.LMAX - 1
    return dict(
        lmax=compact_lens.LMAX,
        potential_knots=k.tolist(),
        angles=len(mu),
        beta_max_pi=1.0 / compact_lens.ANGLE_DIVISOR,
        taper=compact_lens.TAPER,
        wigner_dtype="float32",
        table_bytes=int(12 * n * len(mu) * np.dtype("float32").itemsize),
        potential_dtype="float64",
        interpolation="natural-logL-scaled",
    )


def clock_at(bg, saves):
    """Pin the band to the physical reference, before any Metropolis proposal."""
    from . import ray_bands

    distance = jax.vmap(lambda b: b.tau0 - b.tau(b.lna_rec))(bg[0])[0]
    return ray_bands.epochs(saves[0][0], distance)


def band_layout(ss, chi, measure, clock, *, native):
    """Assemble the radial table once. Both quadrature choices can share it."""
    from dataclasses import asdict
    from . import ray_bands

    spec = shared_sky.Schedule(radials=3, bounded=True, reduce_waves=True, order=6)
    blocks, cache, info, high = ray_bands.builder(ss, chi, measure, spec, clock)
    aux, low = long_waves.make(ss, cache.chi, spec, width=128) if native else ((), None)
    info.update(
        tiles=blocks,
        method="offset-batch",
        schedule=asdict(spec),
        lens_width=None,
        long_count=128 if native else 0,
        coordinate_system="rescaled and moving" if native else "rescaled",
    )

    def bind(moving):
        if moving and low is None:
            raise ValueError("Missing physical low-wave quadrature")
        return common_grid.projector(
            ss,
            blocks,
            spec,
            low if moving else None,
            angles(ss, "local"),
            lens_width=None,
            high_wave=high,
        )

    return bind, cache, aux, info
