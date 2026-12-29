"""Combine scalar sources before the linear wave interpolation in ABCMB.

The four coarse channels are the k-independent monopole, the numerator
of the velocity term, the coefficient of k in the dipole and a common
polarization amplitude. Keep powers of the *query* wavenumber outside
the interpolation. The native Doppler convention depends on this order.
"""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from abcmb.utils import quadrature


def panels(ss):
    """Derive contiguous GEMMs from the physical KSet partition. Check structural zeros once."""
    if ss.ksets is None:
        raise ValueError("Sparse ABCMB KSets required")
    groups = ss.ksets.ksets
    k = np.asarray(ss.k_axis_transfer)
    if k.ndim != 1 or k[0] <= 0 or not np.all(np.diff(k) > 0):
        raise ValueError("Expected ascending positive transfer modes")
    matrix = np.asarray(ss.k_node_matrix)
    starts = np.cumsum([0] + [s.n - 1 for s in groups])
    edges = np.searchsorted(k, [s.k_hi for s in groups[:-1]], side="right")
    bounds = [0, *edges.tolist(), len(k)]
    if matrix.shape != (len(k), int(starts[-1]) + 1) or ss.n_k_cmb != matrix.shape[1]:
        raise ValueError("Invalid ABCMB sparse grid")
    result = []
    for g, (lo, hi) in enumerate(zip(bounds[:-1], bounds[1:], strict=True)):
        if lo == hi:
            continue
        a, b = int(starts[g]), int(starts[g + 1]) + 1
        if np.any(matrix[lo:hi, :a]) or np.any(matrix[lo:hi, b:]):
            raise ValueError("A panel would drop nonzero interpolation coefficients")
        result.append((lo, hi, a, b))
    return tuple(result)


def coarse(ss, pt, bg, params, *, all_modes=False):
    """Return all four smooth fields, comoving distances and the native measure."""
    lna = pt.lna[:-1]
    n = len(pt.k) if all_modes else ss.n_k_cmb
    if hasattr(pt, "optical_sources"):
        fields = pt.optical_sources[..., :n]
        if fields.shape != (4, len(lna), n):
            raise ValueError("Incompatible line-of-sight source layout")
        return fields, bg.tau0 - bg.tau(lna), measure(ss, pt.lna, bg.aH(lna, params))

    def select(x):
        return x[:-1, :n]

    photon = pt.species_perturbations["Photon"]
    baryon = pt.species_perturbations["Baryon"]
    theta = select(baryon["theta"])
    dtheta = select(pt.theta_b_prime)
    eta, deta = select(pt.metric_eta), select(pt.metric_eta_prime)
    alpha, dalpha = select(pt.metric_alpha), select(pt.metric_alpha_prime)
    g = jax.vmap(bg.visibility, in_axes=(0, None))(lna, params)[:, None]
    dg = jax.vmap(bg.visibility_prime, in_axes=(0, None))(lna, params)[:, None]
    ah = bg.aH(lna, params)[:, None]
    dah = bg.aH_prime(lna, params)[:, None] * ah
    attenuation = jax.vmap(bg.expmkappa)(lna)[:, None]
    isw = ss.scale_isw * attenuation
    a = (
        ss.scale_sw * g * (select(photon["delta"]) / 4 + ah * dalpha)
        + ss.scale_isw * g * (eta - ah * dalpha - 2 * ah * alpha)
        + 2 * isw * (ah * deta - dah * alpha - ah**2 * dalpha)
        + ss.scale_dop * ah * (g * dalpha + dg * alpha)
    )
    b = ss.scale_dop * ah * (g * dtheta + dg * theta)
    c = isw * (ah * dalpha + 2 * ah * alpha - eta)
    p = g * (2 * select(photon["sigma"]) + select(photon["G0"]) + select(photon["G2"])) / 8
    return jnp.stack((a, b, c, p)), bg.tau0 - bg.tau(lna), measure(ss, pt.lna, ah[:, 0])


def measure(ss, times, ah):
    lna = times[:-1]
    if ss.recomb_lna_grid is None:
        step = times[-1] - times[-2]
        w = jnp.full_like(lna, step).at[0].set(0.5 * step)
    else:
        t0, w0, _, bp, jc = ss.recomb_lna_grid
        w = quadrature.shifted_grid_weights(t0, w0, bp, jc, times)[:-1].astype(ah.dtype)
    return w / ah


def expand(matrix, fields, blocks):
    """Evaluate each non-overlapping row interval exactly once, including edge knots."""
    return jnp.concatenate(
        [
            jnp.matmul(fields[..., a:b], matrix[lo:hi, a:b].T, precision="highest")
            for lo, hi, a, b in blocks
        ],
        axis=-1,
    )


def combine(values, k, scale_pol):
    """Use the same polarization amplitude in T and E even when scale_pol vanishes."""
    a, b, c, p = values
    return jnp.stack((a + b / k**2, k * c, scale_pol * p, jnp.sqrt(6.0) * p))


def weighted(ss, pt, bg, params, *, blocks):
    fields, chi, measure = coarse(ss, pt, bg, params)
    fine = expand(ss.k_node_matrix, fields, blocks)
    return combine(fine, ss.k_axis_transfer, ss.scale_pol) * measure[None, :, None], chi


def source(ss, *, sparse=True):
    blocks = panels(ss)
    if not sparse:
        blocks = ((0, len(ss.k_axis_transfer), 0, ss.n_k_cmb),)
    return partial(weighted, blocks=blocks)
