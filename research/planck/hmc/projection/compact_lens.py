"""A small-angle, mixed-precision projection of ABCMB's lensing correction.

The angular sampling and sparse phi-phi grid follow DISCO-CMB 1.1.0.
Keep the ABCMB correlation kernels, Limber model, source definition and units.
The tables contain no parameters of a sampled sky.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import roots_legendre

from . import angular


LMAX = 3400
NODE_COUNT = 40
ANGLE_DIVISOR = 16
TAPER = 0.20


class Optics(NamedTuple):
    table: jax.Array
    difference: jax.Array
    weights: jax.Array
    nodes: jax.Array
    interpolate: jax.Array


def knots(top=LMAX, count=NODE_COUNT):
    """Direct phi-phi multipoles, including both endpoints."""
    if not 4 <= count <= top - 1:
        raise ValueError("At least four distinct lensing multipoles are required")
    return np.unique(np.rint(np.geomspace(2, top, count)).astype(np.int32))


def matrix(nodes, top):
    """Natural cubic in log L of [L(L+1)]^2 C_L, without extrapolation."""
    x = np.asarray(nodes, np.float64)
    if x.ndim != 1 or len(x) < 4 or not np.all(np.diff(x) > 0) or x[0] != 2 or x[-1] != top:
        raise ValueError("The strictly increasing potential grid must span [2, Lmax]")
    ell = np.arange(2, top + 1, dtype=np.float64)
    spline = CubicSpline(np.log(x), np.eye(len(x)), axis=0, bc_type="natural", extrapolate=False)
    ratio = (x * (x + 1))[None, :] / (ell * (ell + 1))[:, None]
    weights = spline(np.log(ell)) * ratio**2
    # Enforce collocation even at the far end of the final spline interval.
    weights[x.astype(int) - 2] = np.eye(len(x))
    return weights


def quadrature(top=LMAX, divisor=ANGLE_DIVISOR):
    """Keep the original Legendre weights and apply a cosine-squared roll-off."""
    if divisor < 1 or top < 5:
        raise ValueError("Invalid angular mesh")
    mu, weight = roots_legendre(top + 1024)
    if divisor == 1:
        return mu, weight
    beta = np.pi / divisor
    keep = mu >= np.cos(beta)
    phase = np.clip((np.arccos(mu[keep]) / beta - (1 - TAPER)) / TAPER, 0.0, 1.0)
    if not np.any(keep):
        raise ValueError("Empty angular mesh")
    return mu[keep], weight[keep] * np.cos(0.5 * np.pi * phase) ** 2


def build(top=LMAX, count=NODE_COUNT, divisor=ANGLE_DIVISOR, *, dtype=jnp.float32):
    """Form the Wigner functions and 1 - d_11 in double before one conversion."""
    if not jax.config.x64_enabled or dtype not in (jnp.float32, jnp.float64):
        raise ValueError("Use x64 for building the angular projection")
    k = knots(top, count)
    mu, w = quadrature(top, divisor)
    table = angular._wigner(jnp.asarray(mu)[None, :], length=top - 1)[0]
    return jax.block_until_ready(
        Optics(
            table.astype(dtype),
            (1.0 - table[1]).astype(dtype),
            jnp.asarray(w),
            jnp.asarray(k, dtype=jnp.float64),
            jnp.asarray(matrix(k, top)),
        )
    )


def interpolate(optics, samples):
    if samples.shape[-1] != len(optics.nodes) or samples.dtype != jnp.float64:
        raise ValueError("Expected one FP64 potential sample per knot")
    return jnp.matmul(samples, optics.interpolate.T, precision="highest")


def lensed(optics, raw, pp, nout):
    """One sky. Inputs start at ell=2 and output order is TT, EE, BB, TE.

    Only the *difference* of the two correlation functions is accumulated
    in table precision. Keep the original spectrum and the final addition
    in double. No angle loop or output for unobserved multipoles is needed.
    """
    d, delta, weight, _, _ = optics
    n = d.shape[1]
    if (
        d.shape != (12, n, len(weight))
        or raw.shape != (3, n)
        or pp.shape != (n,)
        or not 1 <= nout <= n
        or raw.dtype != jnp.float64
        or pp.dtype != jnp.float64
    ):
        raise ValueError("Incompatible lens inputs or output range")
    ell = jnp.arange(2, n + 2, dtype=jnp.float64)
    L = ell * (ell + 1)
    factor = (2 * ell + 1) / (4 * jnp.pi)
    power = (raw * factor).astype(d.dtype)
    alpha = (pp * L * factor).astype(d.dtype)
    sigma = jnp.dot(alpha, delta, precision="highest")
    shear = jnp.dot(alpha, d[2], precision="highest")
    xi, plus, minus, cross = angular._correlations(
        power[:, :, None], sigma, shear, (d, L.astype(d.dtype)[:, None]), correction=True
    )

    def inverse(x, index):
        values = (weight * x).astype(d.dtype)
        return (2 * jnp.pi) * jnp.dot(d[index, :nout], values, precision="highest").astype(
            jnp.float64
        )

    t, e, b, x = inverse(xi, 0), inverse(plus, 3), inverse(minus, 4), inverse(cross, 5)
    return jnp.stack(
        (raw[0, :nout] + t, raw[2, :nout] + (e + b) / 2, (e - b) / 2, raw[1, :nout] + x)
    )


def spectra(optics, raw, phi, nout):
    """Batched lensed spectra in microkelvin squared, including zero ell=0,1."""
    if raw.ndim != 3 or phi.ndim != 2 or len(phi) != len(raw):
        raise ValueError("Need one potential per physical sky")
    c = jax.vmap(lambda r, p: lensed(optics, r, p, nout))(raw, phi)
    return jnp.pad(c, ((0, 0), (0, 0), (2, 0))) * (2.7255e6) ** 2
