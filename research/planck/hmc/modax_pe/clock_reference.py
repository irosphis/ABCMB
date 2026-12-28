"""Check all ABCMB conformal-time knots by Gauss quadrature and analytic variations."""

import numpy as np

from .clock import START, Q, V


def primitive(coefficients, order):
    """Integrate d tau/d ln a and its physical derivatives on each short cell.

    There is no adaptive step controller or dense-output interpolation here.
    The reference uses the same five-bin momentum quadrature and radiation
    start as ABCMB. It checks the time integration, not the species model.
    """
    coefficients = np.asarray(coefficients)
    p, dp = coefficients[0], coefficients[1:]
    if coefficients.ndim != 3 or p.shape[1] != 6:
        raise ValueError("Expected Friedmann rows and their columns")
    t = np.linspace(-33.0, 0.0, 10000)
    k = np.searchsorted(t, START, side="right")
    knots = np.r_[START, t[k:]]
    x, w = np.polynomial.legendre.leggauss(order)
    half = 0.5 * np.diff(knots)
    a = np.exp(knots[:-1, None] + half[:, None] * (x + 1.0))[None]
    p0, p1, p2, p3, mass, _ = p.T[..., None, None]
    dm0, dm1, dm2, dm3, dmass, _ = dp.transpose(2, 0, 1)[..., None, None]
    integral, slope = 0.0, 0.0
    for q, v in zip(Q, V, strict=True):
        energy = np.sqrt(q**2 + (mass * a) ** 2)
        integral += v * energy
        slope += v * mass * a**2 / energy
    den = p0 + p1 * a + p2 * a**4 + p3 * integral
    dden = dm0 + dm1 * a + dm2 * a**4 + dm3 * integral + p3 * slope * dmass
    value = a / np.sqrt(den)
    columns = np.concatenate((value[None], -0.5 * value * dden / den))
    increments = np.sum(w * columns, axis=-1) * half
    initial = coefficients[..., 5:6]
    early = initial * np.exp(t[:k] - START)
    late = initial + np.cumsum(increments, axis=-1)
    return np.concatenate((early, late), axis=-1)


def compare(coefficients, **solutions):
    ref = primitive(coefficients, 8)
    t = np.linspace(-33.0, 0.0, 10000)
    if not np.isfinite(ref).all():
        raise ArithmeticError("Invalid reference table")
    out = {}
    for name, values in dict(order4=primitive(coefficients, 4), **solutions).items():
        values = np.asarray(values)
        if values.shape != ref.shape or not np.isfinite(values).all():
            raise ArithmeticError(f"Invalid clock for {name}")
        delta = np.abs(values - ref) / (1.0 + np.abs(ref))
        ind = np.argmax(delta.reshape(len(delta), -1), -1)
        rows, times = np.unravel_index(ind, delta.shape[1:])
        indices = np.arange(len(delta)), rows, times
        out[name] = {
            "max_scaled": delta[indices].tolist(),
            "rms_scaled": np.sqrt((delta**2).mean(axis=(1, 2))).tolist(),
            "row": rows.tolist(),
            "ln_a": t[times].tolist(),
            "reference_at_max": ref[indices].tolist(),
            "estimate_at_max": values[indices].tolist(),
        }
    if max(out["order4"]["max_scaled"]) > 1e-10:
        raise ArithmeticError("The two quadrature orders disagree")
    return out
