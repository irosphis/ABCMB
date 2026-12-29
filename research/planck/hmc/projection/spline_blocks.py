"""Apply a not-a-knot spline with sparse knot data using two boundary slopes per panel."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from scipy.interpolate import CubicSpline


class Blocks(NamedTuple):
    edges: jax.Array
    weights: tuple
    multipoles: jax.Array

    def refine(self, y):
        """Return values and log-wave slopes. The mode axis is last."""
        if y.shape[-1] != self.edges.shape[-1] or y.dtype != self.edges.dtype:
            raise ValueError("Invalid coarse density vector")
        if self.edges.shape[0] != 2 * len(self.weights):
            raise ValueError("Each interpolation panel needs two boundary derivatives")
        edges = jnp.matmul(y, self.edges.T, precision="highest")
        left = 0
        parts = []
        for i, matrix in enumerate(self.weights):
            right = left + matrix.shape[0] - 2
            data = jnp.concatenate((y[..., left:right], edges[..., 2 * i : 2 * i + 2]), axis=-1)
            mapped = jnp.matmul(data, matrix, precision="highest")
            parts.append(mapped.reshape(*y.shape[:-1], 2, -1))
            left = right - 1  # Shared Chebyshev endpoint.
        if left + 1 != y.shape[-1]:
            raise ValueError("Incomplete wave partition")
        joined = jnp.concatenate(parts, axis=-1)
        return joined[..., 0, :], joined[..., 1, :]


def factor(x, matrix, partitions):
    """Preserve the global cubic spline without dropping any off-panel slope response."""
    x, matrix = np.asarray(x), np.asarray(matrix)
    if x.ndim != 1 or len(x) < 4 or x.dtype != np.float64 or not np.all(np.diff(x) > 0):
        raise ValueError("Expected a strictly increasing double precision log grid")
    if (
        matrix.ndim != 2
        or matrix.shape[0] != len(x)
        or matrix.dtype != np.float64
        or not np.isfinite(matrix).all()
    ):
        raise ValueError("Expected one double precision interpolation row per knot")
    slopes = CubicSpline(x, matrix, axis=0)(x, 1)
    boundaries, weights = [], []
    start = left = 0
    for stop, right in partitions:
        if not start + 2 <= stop <= len(x) or not left + 2 <= right <= matrix.shape[1]:
            raise ValueError("Each contiguous panel must cover at least two knots and modes")
        rows = slice(start, stop)
        cols = slice(left, right)
        if matrix[rows, :left].any() or matrix[rows, right:].any():
            raise ValueError("Off-panel interpolation coefficient would be dropped")

        # The residual spline has zero values at every knot of this panel.
        # Its two boundary slopes determine the entire restriction by uniqueness.
        edges = slopes[[start, stop - 1]].copy()
        edges[:, cols] = 0.0
        basis = CubicSpline(
            x[rows], np.zeros((stop - start, 2)), axis=0, bc_type=((1, [1.0, 0.0]), (1, [0.0, 1.0]))
        )(x[rows], 1)
        reconstructed = basis @ edges
        reconstructed[:, cols] = slopes[rows, cols]
        np.testing.assert_allclose(reconstructed, slopes[rows], rtol=2e-11, atol=2e-11)
        v = np.vstack((matrix[rows, cols].T, np.zeros((2, stop - start))))
        d = np.vstack((slopes[rows, cols].T, basis.T))
        weights.append(np.ascontiguousarray(np.hstack((v, d))))
        boundaries.append(edges)
        left, start = right - 1, stop
    if start != len(x) or left + 1 != matrix.shape[1]:
        raise ValueError("Grid not covered by interpolation panels")
    return np.vstack(boundaries), tuple(weights)


def build(ss, multipoles):
    """Compute structural factors on the host before tracing a physical trajectory."""
    if ss.nonlinear or ss.ksets is None or not jax.config.x64_enabled:
        raise ValueError("Use linear, sparse ABCMB lensing with x64 enabled")
    axes = ss.ksets.ksets
    x = np.asarray(ss.lnk_fine)
    cuts = np.searchsorted(x, np.log([s.k_hi for s in axes[:-1]]), side="right")
    counts = 1 + np.cumsum([s.n - 1 for s in axes])
    parts = [(int(i), int(j)) for i, j in zip([*cuts, len(x)], counts, strict=True)]
    edges, weights = factor(x, np.asarray(ss.k_delta_matrix), parts)
    return Blocks(*jax.device_put((edges, weights), ss.lnk_fine.device), multipoles)
