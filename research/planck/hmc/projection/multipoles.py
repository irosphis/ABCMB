"""Static interpolation of sparse, unlensed multipoles before the full Wigner transform."""

import numpy as np
from scipy.interpolate import CubicSpline, make_interp_spline


def matrix(nodes, ell, *, degree=5, dl=True):
    """Return a C-ell to C-ell map. The optional D-ell weighting stays inside the map."""
    knots, q = map(lambda x: np.asarray(x, dtype=np.float64), (nodes, ell))
    if (
        degree not in (3, 5, 7)
        or any(x.ndim != 1 or x.size == 0 or not np.all(np.isfinite(x)) for x in (knots, q))
        or len(knots) <= degree
        or knots[0] < 2
        or q[0] < knots[0]
        or q[-1] > knots[-1]
        or any(not np.all(x == np.rint(x)) or np.any(np.diff(x) <= 0) for x in (knots, q))
    ):
        raise ValueError("Use increasing physical integer multipoles inside the sampled band")
    unit = np.eye(len(knots))
    if degree == 3:
        # Match lens_map.build and the original interpolation reference.
        result = CubicSpline(knots, unit, axis=0)(q)
    else:
        result = make_interp_spline(knots, unit, k=degree, axis=0)(q)
    if dl:
        # The factors of 2 pi cancel. Pre-scale the columns and inverse-scale
        # the rows so the caller still supplies and receives unweighted power.
        result *= (knots * (knots + 1))[None, :] / (q * (q + 1))[:, None]
    if degree != 3 or dl:
        # The discrete operator is exactly an identity row at each sampled ell.
        _, i, j = np.intersect1d(q, knots, assume_unique=True, return_indices=True)
        result[i] = unit[j]
    if not np.isfinite(result).all():
        raise ArithmeticError("Nonfinite multipole weights")
    return result


def replace(context, weights):
    """Only substitute the sparse map. Keep the nonlinear deflection input and Wigner table."""
    import jax
    import jax.numpy as jnp

    geometry, maps = context
    source = maps.multipoles
    if weights.shape != source.shape or weights.dtype != np.float64 or source.dtype != jnp.float64:
        raise ValueError("The alternate map must match the original FP64 target shape")
    return geometry, maps._replace(multipoles=jax.device_put(weights, source.device))


def basis(ss):
    """Take both grids from the actual ABCMB model, including the outer interpolation node."""
    from abcmb.utils import bessel

    return np.asarray(bessel.table_ells(ss.lensing_ells_indices)), np.asarray(ss.lensing_ells)
