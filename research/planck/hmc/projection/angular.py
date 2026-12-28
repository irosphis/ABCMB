"""Precompute the cosmology-independent Wigner functions in ABCMB lensing.

The three native angular recurrences use the same Gauss-Legendre nodes
and twelve Wigner families. Retain them once and evaluate the original
correlation functions in independent angle tiles. All operations use FP64.
"""

from functools import partial
import math

import jax
import jax.numpy as jnp
import numpy as np

FAMILIES = ((0, 0), (1, 1), (1, -1), (2, 2), (2, -2), (2, 0),
            (3, 1), (3, -1), (3, -3), (4, 0), (4, -2), (4, -4))


def recurrence_coefficients(length):
    ell = np.arange(1, length+2, dtype=np.float64)[:, None]
    m, n = np.asarray(FAMILIES).T
    # Substitute a safe denominator before the family starts.
    l = np.maximum(ell, m)
    norm = np.sqrt(((l+1)**2-m**2)*((l+1)**2-n**2))
    a = (l+1)*(2*l+1)/norm
    b = m*n/(l*(l+1))
    c = (l+1)*np.sqrt((l**2-m**2)*(l**2-n**2))/(l*norm)
    return tuple(jnp.asarray(np.where(ell >= m, v, 0.)) for v in (a, b, c))


@partial(jax.jit, static_argnames=("length",))
def _wigner(mu, *, length):
    """Return (angle tile, family, ell, angle) in the same order as lensed_Cls."""
    coefs = recurrence_coefficients(length)
    degree = jnp.asarray([m for m, _ in FAMILIES])[:, None]
    beta = jnp.arccos(mu)
    start = jnp.stack([
        math.sqrt(math.factorial(2*m)/(math.factorial(m+n)*math.factorial(m-n)))
        * jnp.cos(beta/2.)**(m+n) * (-jnp.sin(beta/2.))**(m-n)
        for m, n in FAMILIES], axis=1)
    a0, b0, _ = (coef[0, :, None] for coef in coefs)
    d1 = jnp.where(degree == 0, mu[:, None, :], jnp.where(degree == 1, start, 0.))
    d2 = jnp.where(degree == 0, (3.*mu[:, None, :]**2-1.)/2.,
                   jnp.where(degree == 1, a0*(mu[:, None, :]-b0)*d1,
                             jnp.where(degree == 2, start, 0.)))

    def step(carry, data):
        current, previous = carry
        l, a, b, c = data
        next_d = a[:, None]*(mu[:, None, :]-b[:, None])*current - c[:, None]*previous
        next_d = jnp.where(degree == l+1, start, next_d)
        return (next_d, current), current

    data = (jnp.arange(2, length+2), *(v[1:] for v in coefs))
    _, d = jax.lax.scan(step, (d2, d1), data, unroll=4)
    return d.transpose(1, 2, 0, 3)


def geometry(ss, block=64):
    """Build all geometry on the destination device, with zero-weight padding."""
    if not jax.config.x64_enabled or ss.lensing_mus.dtype != jnp.float64:
        raise ValueError("FP64 Wigner recurrence required")
    if block <= 0 or len(ss.lensing_ells) != ss.l_top - 1:
        raise ValueError("Expected all integer multipoles from two through l_top")
    mu, weights = ss.lensing_mus, ss.lensing_ws
    if float(mu[-1]) != 1. or float(weights[-1]) != 0.:
        raise ValueError("Missing zero-angle deflection reference")
    pad = -len(mu) % block
    padded_mu = jnp.pad(mu, (0, pad)).reshape(-1, block)
    w = jnp.pad(weights, (0, pad)).reshape(-1, block)
    d = _wigner(padded_mu, length=len(ss.lensing_ells))
    index, slot = divmod(len(mu)-1, block)
    d11_at_zero = d[index, 1, :, slot]
    return jax.tree.map(jax.lax.stop_gradient, (d, w, d11_at_zero))


def correlate(geom, unlensed, pp, nout):
    """Unbatched ABCMB correlation functions, with a single exponential per (l, mu)."""
    table, weights, reference = geom
    if unlensed.shape != (3, len(pp)) or len(pp) != table.shape[2] or not 0 < nout <= len(pp):
        raise ValueError("Invalid dimensions for lensed spectra")
    ell = jnp.arange(2, len(pp)+2, dtype=pp.dtype)
    L = ell*(ell+1.)
    factor = (2.*ell+1.)/(4.*jnp.pi)
    deflection = factor*L*pp
    c0 = jnp.dot(deflection, reference)
    tt, te, ee = (unlensed*factor)[:, :, None]
    L = L[:, None]

    def angle(tile):
        d, w = tile
        d00, d11, d1m1, d22, d2m2, d20, d31, d3m1, d3m3, d40, d4m2, d4m4 = d
        sigma = c0 - deflection @ d11
        g = deflection @ d1m1
        # Every X in the native equation contains exp(-L*sigma/4).
        # Pull two such factors out of each term and keep the offsets.
        atten = jnp.exp(-0.5*L*sigma)
        x0p = -0.25*L
        x22 = 0.25*jnp.sqrt(L*(L-2.))*jnp.exp(0.5*sigma)
        x02 = jnp.exp(sigma)
        x02p = -0.25*(L-4.)*x02
        x12 = -0.5*jnp.sqrt(L-2.)*jnp.exp((2./3.)*sigma)
        x13 = -0.5*jnp.sqrt(L-6.)*jnp.exp((5./3.)*sigma)
        x24 = 0.25*jnp.sqrt((L-12.)*(L-6.))*jnp.exp(2.5*sigma)
        xi = jnp.sum(tt*atten*(d00 + 0.5*L*g*d1m1
                     + g*g*(x0p*x0p*d00 + x22*x22*d2m2)), axis=0)
        plus = jnp.sum(ee*atten*(x02*x02*d22 + 2.*g*x13*x12*d31
                       + g*g*(x02p*x02p*d22 + x24*x22*d40)), axis=0)
        minus = jnp.sum(ee*atten*(x02*x02*d2m2 + g*(x12*x12*d1m1 + x13*x13*d3m3)
                        + 0.5*g*g*(2.*x02p*x02p*d2m2 + x22*x22*d00 + x24*x24*d4m4)), axis=0)
        cross = jnp.sum(te*atten*(x02*d20 + g*2.*x0p/jnp.sqrt(L)*(x12*d11 + x13*d3m1)
                        + 0.5*g*g*((2.*x02p*x0p+x22*x22)*d20 + x22*x24*d4m2)), axis=0)

        def integrate(dmn, corr):
            return dmn[:nout] @ (corr*w)
        return jnp.stack((integrate(d00, xi), integrate(d20, cross),
                          integrate(d22, plus), integrate(d2m2, minus)))

    sums = 2.*jnp.pi*jnp.sum(jax.lax.map(angle, (table, weights)), axis=0)
    tt_out, te_out, plus, minus = sums
    return tt_out, te_out, (plus+minus)/2., pp[:nout], (plus-minus)/2.


def from_nodes(ss, geom, raw, table, bg, params):
    """Use ABCMB's interpolation and physical lensing potential at fixed geometry."""
    from abcmb.utils import bessel
    from interpax import CubicSpline

    nodes = bessel.table_ells(ss.lensing_ells_indices)
    smooth = jax.vmap(lambda c: CubicSpline(nodes, c, check=False)(ss.lensing_ells))(raw)
    potential = ss.lensing_Cl(ss.lensing_ells, table, bg, params)
    result = correlate(geom, smooth, potential, len(ss.ells))
    return tuple(c[ss.ells - 2] for c in result)


def from_native(ss, geom, table, bg, params):
    """Keep ABCMB's moving radial grid, including its derivatives, at all points."""
    if not ss.use_bessel_tables:
        raise ValueError("Tabulated radial functions are required")
    raw = jax.vmap(ss.Cl_one_ell, in_axes=(0, None, None, None))(
        ss.lensing_ells_indices, table, bg, params)
    return from_nodes(ss, geom, jnp.stack(raw), table, bg, params)
