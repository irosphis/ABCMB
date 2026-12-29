"""Knot-level exactness for an irregular cubic interpolation problem."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.interpolate import CubicSpline

from .spline_blocks import Blocks, factor


def fixture():
    rng = np.random.default_rng(2052)
    x = np.cumsum(rng.uniform(0.03, 0.06, size=75))
    matrix = np.zeros((len(x), 17))
    parts = [(31, 8), (33, 12), (75, 17)]
    start = left = 0
    for stop, right in parts:
        matrix[start:stop, left:right] = rng.normal(size=(stop - start, right - left))
        start, left = stop, right - 1
    return x, matrix, parts


def test_reconstruct_rows_and_all_slopes():
    x, matrix, parts = fixture()
    slope = CubicSpline(x, matrix, axis=0)(x, 1)
    assert np.any(slope[:31, 12:] != 0)  # A far panel influences the first one.
    edges, weights = factor(x, matrix, parts)
    op = Blocks(*jax.device_put((edges, weights)), jnp.zeros(0))

    def ref(y):
        return y @ matrix.T, y @ slope.T

    eye = jnp.eye(17)
    dx = jnp.sin(eye + 4.0)
    for func in (
        lambda f: jax.jvp(f, (eye,), (dx,)),
        lambda f: jax.grad(lambda v: sum(jnp.sin(z).sum() for z in f(v)))(eye),
    ):
        a = func(ref)
        b = func(jax.jit(op.refine))
        for first, second in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True):
            np.testing.assert_allclose(first, second, atol=2.0e-10, rtol=1.0e-11)


def test_incomplete_or_incompatible_partition_is_rejected():
    x, matrix, parts = fixture()
    with pytest.raises(ValueError):
        factor(x, matrix, parts[:-1])
    with pytest.raises(ValueError):
        factor(x, matrix, [(1, 8), (33, 12), (75, 17)])
    matrix[0, -1] = 1.0e-40
    with pytest.raises(ValueError, match="Off-panel"):
        factor(x, matrix, parts)
