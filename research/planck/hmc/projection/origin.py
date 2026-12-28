"""Separate moving wave numbers and moving time quadrature at the reference point."""

import argparse
import json
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from abcmb.utils import bessel
from abcmb.utils.batching import jvp_stage
from boltzmann import prepare, stages
from operator_table import interpolate, radial_grid, transform


def geometry(ss, z, dz, pt, dpt):
    """Get only derivatives that cannot cancel between the two projections."""
    def grid(table, bg, p):
        _, ah, tau, w, tau0 = ss._transfer_sources(table, bg, p)
        return tau0 - tau, w / ah

    @eqx.filter_jit
    def extract(table, bg, params, dtable, dbg, dparams):
        channels = jax.vmap(ss._transfer_sources)(table, bg, params)[0]
        primals, tangent = jvp_stage(jax.vmap(grid), (table, bg, params), (dtable, dbg, dparams))
        return jnp.stack(channels, axis=1)[0], primals, tangent

    channels, (chi, w), (dchi, dw) = extract(pt, *z, dpt, *dz)
    return channels, chi[0], w[0], dchi[0, 0], dw[0, 0]


def diagnose(ss, z, dz, pt, dpt, low=0, taper=False):
    fields, ref, measure, dchi, dw = geometry(ss, z, dz, pt, dpt)
    k = ss.k_axis_transfer
    power = 4 * jnp.pi * z[1]["A_s"][0] * (k / ss.k_pivot)**(z[1]["n_s"][0] - 1) / k
    tilt = z[1]["n_s"][0]

    # All three expressions coincide at the fiducial point. Cosmological
    # derivatives of the sampled sources and primordial parameters cancel.
    def derivative(idx, channels, chi, w, dchi, dw):
        def tt(physical_k, distance, weighted, spectrum, q):
            radial = radial_grid(idx[None], physical_k, distance)[0, :3]
            transfer = jnp.sum(radial * weighted[:3], axis=(0, 2))
            return jnp.trapezoid(transfer**2 * spectrum, q)

        def three(x):
            physical, weights = chi + x * dchi, w + x * dw
            scaled, q = transform(channels, physical, k, chi, w, weights, low, taper)
            shifted = interpolate(channels, k, q)
            pq = power * (q / k)**(tilt - 2)
            native = tt(k, physical, channels.swapaxes(1, 2) * weights, power, k)
            moved_k = tt(q, physical, shifted.swapaxes(1, 2) * weights, pq, q)
            shared = tt(k, chi, scaled, pq, q)
            return jnp.array([native, moved_k, shared])

        return jax.jvp(three, (0.,), (1.,))

    one = jax.jit(derivative)
    nodes = np.asarray(bessel.table_ells(ss.lensing_ells_indices))
    targets = [2, 3, 4, 6, 8, 10, 15, 20, 30, 50, 100, 220, 800, 1500, 2500]
    results = []
    for j in np.unique([np.argmin(abs(nodes - t)) for t in targets]):
        idx = ss.lensing_ells_indices[j]
        val, slopes = jax.device_get(one(idx, fields, ref, measure, dchi, dw))
        np.testing.assert_allclose(val, val[0], rtol=2e-12, atol=0)
        # Convert derivatives per unit omega_b to microkelvin squared.
        delta = np.diff(slopes) * (2.7255e6)**2
        results.append(dict(ell=int(nodes[j]), wave=float(delta[0]), time=float(delta[1]),
                            total=float(delta.sum())))
    return dict(parameter="omega_b", spectrum="unlensed TT", unit="uK^2 per unit omega_b",
                dlog_scale=float(dchi[0] / ref[0]), low=low, taper=taper, rows=results)


def main(output, low, taper):
    hmc = Path(__file__).resolve().parents[1]
    x = jnp.asarray(json.loads((hmc / "stage/points.json").read_text())["seed_x"])[:, :6]
    model = prepare(x, grid="sparse", implicit_jvp="cyclic", indexed_saves=True,
                    compact_history=True, row_major=True)
    _, (background, evolve, _) = stages(model)
    z, dz, _ = background(x, True)
    pt, dpt = evolve(z, dz)
    result = diagnose(model.SS, z, dz, pt, dpt, low, taper)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--low", type=int, default=0)
    parser.add_argument("--taper", action="store_true")
    opts = parser.parse_args()
    main(opts.output, opts.low, opts.taper)
