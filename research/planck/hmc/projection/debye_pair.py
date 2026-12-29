"""Tabulate both adjacent Debye functions used by the moving FP64 line of sight."""

from typing import NamedTuple

import numpy as np

from .local import debye

# Dimensionless x = k chi. Four units cover less than one oscillation.
WIDTH = 4
SEGMENTS = 2048
DEGREE = 18
KNOTS = (DEGREE + 1) * SEGMENTS
LIMIT = WIDTH * SEGMENTS
TILE = 32


class Layout(NamedTuple):
    width: int
    degree: int
    tile: int
    mixed_branch: bool

    @property
    def segments(self):
        return LIMIT // self.width

    @property
    def knots(self):
        return self.segments * (self.degree + 1)


DEFAULT = Layout(WIDTH, DEGREE, TILE, False)
CROSSING = Layout(WIDTH, DEGREE, TILE, True)
MEDIUM = Layout(2, 14, 32, True)
SHORT = Layout(1, 12, 1, True)


def layout(name):
    return {"crossing64": CROSSING, "medium64": MEDIUM, "short64": SHORT}.get(name, DEFAULT)


def pack(table, grid=DEFAULT):
    """Store adjacent (j_l, j_{l+1}) coefficients in tiles of consecutive segments.

    For a wide tile, consecutive segments give contiguous double pairs
    at a fixed Horner degree. A tile of one stores all coefficients for
    the same segment contiguously.
    """
    if table.ndim != 3 or table.shape[1:] != (grid.knots, 2) or table.dtype != np.float64:
        raise ValueError("Require one FP64 coefficient table per multipole")
    if grid.segments % grid.tile:
        raise ValueError("Incomplete radial coefficient tile")
    grouped = table.reshape(len(table), grid.segments // grid.tile, grid.tile, grid.degree + 1, 2)
    return grouped.swapaxes(2, 3).reshape(table.shape)


def operators(degree=DEGREE):
    """Projection at Chebyshev roots and a separate map to the local power basis."""
    n = degree + 1
    angle = np.pi * (np.arange(n) + 0.5) / n
    weights = np.cos(np.outer(angle, np.arange(n))) * (2.0 / n)
    weights[:, 0] *= 0.5
    convert = np.zeros((n, n))
    for i, e in enumerate(np.eye(n)):
        coeff = np.polynomial.chebyshev.cheb2poly(e)
        convert[i, : len(coeff)] = coeff
    return np.cos(angle), weights, convert


def coefficients(spec, grid=DEFAULT):
    """Cache only analytic Debye pieces above the original three transition points.

    Never interpolate through the transition. An unused segment is zero. Evaluate
    the oscillatory functions in extended host precision when available.
    """
    spec = np.asarray(spec)
    if spec.ndim != 2 or spec.shape[1] != 8 or not len(spec) or not np.isfinite(spec).all():
        raise ValueError("Expected finite ABCMB radial specifications")
    limits = spec[:, 3::2]
    high = limits.min(-1) if grid.mixed_branch else limits.max(-1)
    start = np.floor(high / grid.width).astype(int)
    if np.any(grid.width * start <= spec[:, 0] + 1.5):
        raise ValueError("A Debye segment could touch the turning point")
    nodes, weights, convert = operators(grid.degree)
    dt = np.longdouble
    pi = np.arccos(dt(-1.0))
    table = np.zeros((len(spec), grid.segments, grid.degree + 1, 2))
    for i, (ell, first) in enumerate(zip(spec[:, 0], start, strict=True)):
        if first >= grid.segments:
            continue
        base = grid.width * (np.arange(first, grid.segments, dtype=dt) + 0.5)
        x = base[:, None] + (grid.width / 2) * nodes.astype(dt)[None, :]
        # Project before changing basis. Multiplying the two maps first
        # amplifies cancellation when applied to smooth samples.
        for side in (0, 1):
            values = debye(dt(ell) + side, x, pi=pi).astype(np.float64)
            table[i, first:, :, side] = (values @ weights) @ convert
    if not np.isfinite(table).all():
        raise ArithmeticError("Nonfinite paired radial coefficients")
    return table.reshape(len(spec), grid.knots, 2)
