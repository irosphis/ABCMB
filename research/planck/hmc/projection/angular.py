"""Precompute the cosmology-independent Wigner functions in ABCMB lensing.

The three native angular recurrences use the same Gauss-Legendre nodes
and twelve Wigner families. Retain them once and evaluate the original
correlation functions in independent angle tiles. The optional residual
path also supports FP32 storage and sums after FP64 geometry setup.
"""

from functools import partial
import math
from typing import NamedTuple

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


class CorrectionGeometry(NamedTuple):
    table: jax.Array
    weights: jax.Array
    reference: jax.Array


def geometry(ss, block=64, *, fraction=None, precision="float64"):
    """Build the native geometry, or an optional residual on a fraction of the sky angle."""
    if precision not in ("float64", "float32") or (fraction is None and precision != "float64"):
        raise ValueError("FP32 angular sums require the correction form")
    if fraction is not None and not 0. < fraction <= 1.:
        raise ValueError("The maximum angle as a fraction of pi must be in (0, 1]")
    if not jax.config.x64_enabled or ss.lensing_mus.dtype != jnp.float64:
        raise ValueError("FP64 Wigner recurrence required")
    if block <= 0 or len(ss.lensing_ells) != ss.l_top - 1:
        raise ValueError("Expected all integer multipoles from two through l_top")
    mu, weights = ss.lensing_mus, ss.lensing_ws
    if float(mu[-1]) != 1. or float(weights[-1]) != 0.:
        raise ValueError("Missing zero-angle deflection reference")
    if fraction is not None and fraction < 1.:
        angle = np.arccos(np.asarray(mu))
        selected = np.flatnonzero(angle <= np.pi*fraction)
        if len(selected) < 2:
            raise ValueError("No nonzero integration weights in the selected angular range")
        # A C2 window reduces ringing from the new upper limit.
        u = np.clip((angle[selected]/(np.pi*fraction)-.8)*5., 0., 1.)
        taper = 1.-u**3*(10.-15.*u+6.*u**2)
        mu, weights = mu[selected], weights[selected]*jnp.asarray(taper)
    pad = -len(mu) % block
    padded_mu = jnp.pad(mu, (0, pad)).reshape(-1, block)
    w = jnp.pad(weights, (0, pad)).reshape(-1, block)
    d = _wigner(padded_mu, length=len(ss.lensing_ells))
    index, slot = divmod(len(mu)-1, block)
    d11_at_zero = d[index, 1, :, slot]
    geom = jax.tree.map(jax.lax.stop_gradient, (d, w, d11_at_zero))
    if fraction is not None:
        return CorrectionGeometry(*(x.astype(precision) for x in geom))
    return geom


def _correlations(powers, sigma, g, fixed, *, correction, panel=False):
    d, L = fixed
    d00, d11, d1m1, d22, d2m2, d20, d31, d3m1, d3m3, d40, d4m2, d4m4 = d
    tt, te, ee = powers
    # Every X in the native equation contains exp(-L*sigma/4).
    # Pull two such factors out of each term and keep the offsets.
    if correction:
        # expm1 avoids subtracting two large nearly equal correlations at low ell.
        change = jnp.expm1(-0.5*L*sigma)
        atten = 1.+change
    else:
        atten = jnp.exp(-0.5*L*sigma)
    x0p = -0.25*L
    x22 = 0.25*jnp.sqrt(L*(L-2.))*jnp.exp(0.5*sigma)
    x02 = jnp.exp(sigma)
    x02p = -0.25*(L-4.)*x02
    x12 = -0.5*jnp.sqrt(L-2.)*jnp.exp((2./3.)*sigma)
    x13 = -0.5*jnp.sqrt(L-6.)*jnp.exp((5./3.)*sigma)
    x24 = 0.25*jnp.sqrt((L-12.)*(L-6.))*jnp.exp(2.5*sigma)

    def sum_terms(power, dmn, leading, first, second):
        if panel:
            # All directional spectra use the same angular kernels.
            terms = (leading*dmn+atten*(first+second) if correction
                     else atten*(leading*dmn+first+second))
            return jnp.dot(power[:, 0], terms, precision="highest")
        if correction:
            return jnp.sum(power*(leading*dmn+atten*(first+second)), axis=0)
        return jnp.sum(power*atten*(leading*dmn+first+second), axis=0)

    t, p, x = 1., x02*x02, x02
    if correction:
        t = change
        p = change+atten*jnp.expm1(2.*sigma)
        x = change+atten*jnp.expm1(sigma)
    xi = sum_terms(tt, d00, t, 0.5*L*g*d1m1, g*g*(x0p*x0p*d00+x22*x22*d2m2))
    plus = sum_terms(ee, d22, p, 2.*g*x13*x12*d31, g*g*(x02p*x02p*d22+x24*x22*d40))
    minus = sum_terms(ee, d2m2, p, g*(x12*x12*d1m1+x13*x13*d3m3),
                      0.5*g*g*(2.*x02p*x02p*d2m2+x22*x22*d00+x24*x24*d4m4))
    cross = sum_terms(te, d20, x, g*2.*x0p/jnp.sqrt(L)*(x12*d11+x13*d3m1),
                      0.5*g*g*((2.*x02p*x0p+x22*x22)*d20+x22*x24*d4m2))
    return xi, plus, minus, cross


def _response(correlations, powers, variance, shear, geometry):
    """Different angles do not mix until the final Wigner transform.

    The input powers enter linearly. For each output angle only two
    scalar derivatives of the nonlinear kernels are needed, regardless
    of how many physical columns surround this function.
    """
    @jax.custom_jvp
    def evaluate(p, s, g, fixed):
        return correlations(p, s, g, fixed)

    @evaluate.defjvp
    def rule(primals, tangents):
        p, s, g, fixed = primals
        dp, ds, dg, _ = tangents
        value, apply = jax.linearize(lambda a, b: correlations(p, a, b, fixed), s, g)
        d_s = apply(jnp.ones_like(s), jnp.zeros_like(g))
        d_g = apply(jnp.zeros_like(s), jnp.ones_like(g))
        direct = correlations(dp, s, g, fixed, panel=True)
        return value, jax.tree.map(lambda a, b, c: a+b*ds+c*dg, direct, d_s, d_g)

    return evaluate(powers, variance, shear, jax.lax.stop_gradient(geometry))


def correlate(geom, unlensed, pp, nout, *, response=False):
    """Unbatched ABCMB correlation functions, with a single exponential per (l, mu)."""
    table, weights, reference = jax.lax.stop_gradient(geom) if response else geom
    if unlensed.shape != (3, len(pp)) or len(pp) != table.shape[2] or not 0 < nout <= len(pp):
        raise ValueError("Invalid dimensions for lensed spectra")
    correction = isinstance(geom, CorrectionGeometry)
    dtype = table.dtype
    ell = jnp.arange(2, len(pp)+2, dtype=dtype)
    L = ell*(ell+1.)
    factor = (2.*ell+1.)/(4.*jnp.pi)
    deflection = factor*L*pp.astype(dtype)
    c0 = jnp.dot(deflection, reference)
    tt, te, ee = (unlensed.astype(dtype)*factor)[:, :, None]
    L = L[:, None]

    correlations = partial(_correlations, correction=correction)

    def angle(tile):
        d, w = tile
        d00, d11, d1m1, d22, d2m2, d20 = d[:6]
        if correction:
            sigma = jnp.dot(deflection, reference[:, None]-d11, precision="highest")
            g = jnp.dot(deflection, d1m1, precision="highest")
        else:
            sigma = c0 - deflection @ d11
            g = deflection @ d1m1

        if response:
            xi, plus, minus, cross = _response(correlations, (tt, te, ee), sigma, g, (d, L))
        else:
            xi, plus, minus, cross = correlations((tt, te, ee), sigma, g, (d, L))

        def integrate(dmn, corr):
            if correction:
                return jnp.dot(dmn[:nout], corr*w, precision="highest")
            return dmn[:nout] @ (corr*w)
        return jnp.stack((integrate(d00, xi), integrate(d20, cross),
                          integrate(d22, plus), integrate(d2m2, minus)))

    sums = 2.*jnp.pi*jnp.sum(jax.lax.map(angle, (table, weights)), axis=0)
    tt_out, te_out, plus, minus = sums.astype(unlensed.dtype)
    ee_out = (plus+minus)/2.
    if correction:
        tt_out += unlensed[0, :nout]
        te_out += unlensed[1, :nout]
        ee_out += unlensed[2, :nout]
    return tt_out, te_out, ee_out, pp[:nout], (plus-minus)/2.


def from_nodes(ss, geom, raw, table, bg, params, *, response=False):
    """Use ABCMB's interpolation and physical lensing potential at fixed geometry."""
    from abcmb.utils import bessel
    from interpax import CubicSpline

    nodes = bessel.table_ells(ss.lensing_ells_indices)
    smooth = jax.vmap(lambda c: CubicSpline(nodes, c, check=False)(ss.lensing_ells))(raw)
    potential = ss.lensing_Cl(ss.lensing_ells, table, bg, params)
    result = correlate(geom, smooth, potential, len(ss.ells), response=response)
    return tuple(c[ss.ells - 2] for c in result)


def from_native(ss, geom, table, bg, params):
    """Keep ABCMB's moving radial grid, including its derivatives, at all points."""
    if not ss.use_bessel_tables:
        raise ValueError("Tabulated radial functions are required")
    raw = jax.vmap(ss.Cl_one_ell, in_axes=(0, None, None, None))(
        ss.lensing_ells_indices, table, bg, params)
    return from_nodes(ss, geom, jnp.stack(raw), table, bg, params)
