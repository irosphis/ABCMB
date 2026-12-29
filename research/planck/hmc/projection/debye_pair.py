"""Tabulate both adjacent Debye functions used by the moving FP64 line of sight."""

import numpy as np

from .local import debye

# Dimensionless x = k chi. Four units cover less than one oscillation.
WIDTH = 4
SEGMENTS = 2048
DEGREE = 18
KNOTS = (DEGREE + 1) * SEGMENTS
LIMIT = WIDTH * SEGMENTS
TILE = 32


def pack(table):
    """Store adjacent (j_l, j_{l+1}) coefficients in 32-segment tiles.

    Consecutive k lanes now read consecutive double pairs at a fixed
    Horner degree. Keep the external dimensions and stride per multipole.
    """
    if table.ndim != 3 or table.shape[1:] != (KNOTS, 2) or table.dtype != np.float64:
        raise ValueError("Require one FP64 coefficient table per multipole")
    if SEGMENTS % TILE:
        raise ValueError("Incomplete radial coefficient tile")
    grouped = table.reshape(len(table), SEGMENTS // TILE, TILE, DEGREE + 1, 2)
    return grouped.swapaxes(2, 3).reshape(table.shape)


def operators():
    """Projection at Chebyshev roots and a separate map to the local power basis."""
    n = DEGREE + 1
    angle = np.pi * (np.arange(n) + 0.5) / n
    weights = np.cos(np.outer(angle, np.arange(n))) * (2.0 / n)
    weights[:, 0] *= 0.5
    convert = np.zeros((n, n))
    for i, e in enumerate(np.eye(n)):
        coeff = np.polynomial.chebyshev.cheb2poly(e)
        convert[i, : len(coeff)] = coeff
    return np.cos(angle), weights, convert


def coefficients(spec):
    """Cache only analytic Debye pieces above the original three transition points.

    Never interpolate through the transition. An unused segment is zero. Evaluate
    the oscillatory functions in extended host precision when available.
    """
    spec = np.asarray(spec)
    if spec.ndim != 2 or spec.shape[1] != 8 or not len(spec) or not np.isfinite(spec).all():
        raise ValueError("Expected finite ABCMB radial specifications")
    high = spec[:, 3::2].max(-1)
    start = np.floor(high / WIDTH).astype(int)
    if np.any(WIDTH * start <= spec[:, 0] + 1.5):
        raise ValueError("A Debye segment could touch the turning point")
    nodes, weights, convert = operators()
    dt = np.longdouble
    pi = np.arccos(dt(-1.0))
    table = np.zeros((len(spec), SEGMENTS, DEGREE + 1, 2))
    for i, (ell, first) in enumerate(zip(spec[:, 0], start, strict=True)):
        if first >= SEGMENTS:
            continue
        base = WIDTH * (np.arange(first, SEGMENTS, dtype=dt) + 0.5)
        x = base[:, None] + (WIDTH / 2) * nodes.astype(dt)[None, :]
        # Project before changing basis. Multiplying the two maps first
        # amplifies cancellation when applied to smooth samples.
        for side in (0, 1):
            values = debye(dt(ell) + side, x, pi=pi).astype(np.float64)
            table[i, first:, :, side] = (values @ weights) @ convert
    if not np.isfinite(table).all():
        raise ArithmeticError("Nonfinite paired radial coefficients")
    return table.reshape(len(spec), KNOTS, 2)
