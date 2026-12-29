"""Cache only the linear maps in the linear-matter ABCMB lensing path.

Moving lens distances, the k lookup, the density, the primordial power,
the Limber integral and the Wigner correlation all remain differentiated.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from abcmb.spectrum import SpectrumSolver
from abcmb.utils import bessel, interpolators
from scipy.interpolate import CubicSpline

from . import spline_blocks
from .angular import correlate


class Maps(NamedTuple):
    density: jax.Array
    slope: jax.Array
    multipoles: jax.Array


def build(ss, *, compact=False):
    """The two not-a-knot operators do not depend on any sampled parameters."""
    if ss.ksets is None or ss.nonlinear or not ss.use_bessel_tables:
        raise ValueError("Only the sparse, linear and tabulated ABCMB lensing path is supported")
    nodes = np.asarray(bessel.table_ells(ss.lensing_ells_indices), dtype=np.float64)
    ell = np.asarray(ss.lensing_ells)
    if not jax.config.x64_enabled or ell.min() < nodes.min() or ell.max() > nodes.max():
        raise ValueError("Require x64 and a lensing basis covering all projected multipoles")
    interpolation = CubicSpline(nodes, np.eye(len(nodes)), axis=0)(ell)
    x = np.asarray(ss.lnk_fine)
    matrix = np.asarray(ss.k_delta_matrix)
    if len(x) < 4 or matrix.shape != (len(x), ss.n_k_cmb) or not np.all(np.diff(x) > 0):
        raise ValueError("Invalid lensing interpolation matrix")
    np.testing.assert_allclose(np.diff(x), np.diff(x)[0], rtol=1.0e-10, atol=0.0)
    if compact:
        return spline_blocks.build(ss, jax.device_put(interpolation, ss.lnk_fine.device))
    slopes = CubicSpline(x, matrix, axis=0)(x, 1)
    return Maps(*jax.device_put((matrix, slopes, interpolation), ss.lnk_fine.device))


def hermite(x, values, slopes, q):
    """Evaluate at clipped log wavenumbers. Only integer segment selection is discrete."""
    u = (q - x[0]) * ((len(x) - 1) / (x[-1] - x[0]))
    i = jnp.clip(jnp.floor(u).astype(jnp.int32), 0, len(x) - 2)
    h = x[i + 1] - x[i]
    t = (q - x[i]) / h
    v = values[i]
    diff = values[i + 1] - v
    m = h * slopes[i]
    n = h * slopes[i + 1]
    return v + t * (m + t * (3 * diff - 2 * m - n + t * (m + n - 2 * diff)))


class LinearLens:
    """Use upstream integration and transfer functions. Replace only the knot slope solve."""

    lensing_Cl = SpectrumSolver.lensing_Cl
    lensing_power_spectrum = SpectrumSolver.lensing_power_spectrum
    Pk_lin = SpectrumSolver.Pk_lin
    primordial_spectrum = SpectrumSolver.primordial_spectrum

    def __init__(self, ss, maps):
        if ss.nonlinear or ss.ksets is None:
            raise ValueError("Linear sparse lensing required")
        self.nonlinear = ss.nonlinear
        self.k_pivot = ss.k_pivot
        self.n_lna_lensing = ss.n_lna_lensing
        self.x = ss.lnk_fine
        self.n = ss.n_k_cmb
        self.maps = maps

    def _delta_at_k(self, k, PT, delta):
        nodes = PT.k[: self.n]
        query = jnp.atleast_1d(k)
        clipped = jnp.clip(query, nodes[0], nodes[-1])
        y = delta[: self.n] / nodes**2
        if isinstance(self.maps, spline_blocks.Blocks):
            values, slopes = self.maps.refine(y)
        else:
            values = jnp.dot(self.maps.density, y, precision="highest")
            slopes = jnp.dot(self.maps.slope, y, precision="highest")
        inside = hermite(self.x, values, slopes, jnp.log(clipped)) * clipped**2
        tail = interpolators.loglog_interp(query, PT.k, jnp.abs(delta))
        return jnp.where(query <= nodes[-1], jnp.abs(inside), tail).reshape(jnp.shape(k))


def potential(lens, ells, pt, bg, params, *, bounded=False, tilt_moment=False):
    """Evaluate the same Limber integral, limiting live wave lookups to one time block.

    The original full vmap expands 500 times by 3761 multipoles by all
    physical tangent directions. Keep the original ordered trapezoid over
    its 500 scalar integrands. Only the producer of that array changes.
    """
    if tilt_moment and (not isinstance(lens, LinearLens) or lens.nonlinear):
        raise ValueError("The tilt moment requires ABCMB's linear matter spectrum")
    if isinstance(getattr(lens, "maps", None), spline_blocks.Blocks):
        from . import factored_limber

        return factored_limber.potential(lens, ells, pt, bg, params, tilt_moment=tilt_moment)
    if not bounded and not tilt_moment:
        return lens.lensing_Cl(ells, pt, bg, params)

    # Mirror SpectrumSolver.lensing_Cl, including the safe observer point.
    times = jnp.linspace(bg.lna_rec, 0.0, lens.n_lna_lensing)
    last_scattering = bg.tau0 - bg.tau(bg.lna_rec)

    def integrand(time):
        at = jnp.where(time < 0.0, time, times[-2])
        chi = bg.tau0 - bg.tau(at)
        k = (ells + 0.5) / chi
        window = (last_scattering - chi) / last_scattering / chi
        power = lens.lensing_power_spectrum(k, at, pt, bg, params)
        value = jnp.where(time < 0.0, chi / bg.aH(at, params) * window**2 * power, 0.0)
        if tilt_moment:
            # Use the actual Limber k even when the density lookup clips its query.
            return value, value * jnp.log(k / lens.k_pivot)
        return value

    if bounded:
        values = jax.lax.map(integrand, times, batch_size=min(25, len(times)))
    else:
        values = jax.vmap(integrand)(times)
    coeff = 8.0 * jnp.pi**2 / (ells + 0.5) ** 3
    return jax.tree.map(lambda v: coeff * jnp.trapezoid(v, times, axis=0), values)


def with_potential(ss, context, raw, pp, *, response=False):
    """Apply the full angular map after assembling every physical potential column."""
    geom, maps = context
    smooth = jnp.matmul(raw, maps.multipoles.T, precision="highest")
    result = correlate(geom, smooth, pp, len(ss.ells), response=response)
    return tuple(c[ss.ells - 2] for c in result)


def from_nodes(ss, context, raw, pt, bg, params, *, response=False, bounded=False):
    _, maps = context
    pp = potential(LinearLens(ss, maps), ss.lensing_ells, pt, bg, params, bounded=bounded)
    return with_potential(ss, context, raw, pp, response=response)
