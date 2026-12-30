"""Static multipole weights, linear physical tangents and endpoint preservation."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.interpolate import CubicSpline, make_interp_spline

from .multipoles import matrix, replace


class Maps(NamedTuple):
    multipoles: jax.Array
    constant: object


K = np.array([2, 3, 4, 5, 7, 9, 12, 15, 20, 25, 30, 35, 40])
Q = np.arange(2, 39)


@pytest.mark.parametrize("degree", (3, 5, 7))
@pytest.mark.parametrize("dl", (False, True))
def test_values_and_columns(degree, dl):
    r = np.random.default_rng(72).normal(size=(7, 2, 3, len(K)))
    weights = matrix(K, Q, degree=degree, dl=dl)
    y = r * (K * (K + 1) if dl else 1.0)
    expected = make_interp_spline(K, y, k=degree, axis=-1)(Q) / (Q * (Q + 1) if dl else 1.0)
    if degree == 3 and not dl:
        np.testing.assert_array_equal(weights, CubicSpline(K, np.eye(len(K)))(Q))
    else:
        np.testing.assert_array_equal(weights[K[:-1] - 2], np.eye(len(K))[:-1])

    with jax.enable_x64(True):
        g, c = object(), object()
        a, maps = replace((g, Maps(jnp.zeros_like(weights), c)), weights)
        assert a is g and maps.constant is c

        def interpolate(z):
            return jnp.matmul(z, maps.multipoles.T, precision="highest")

        def all_columns(v, tangents):
            p, apply = jax.linearize(interpolate, v)
            return p, jax.vmap(apply)(tangents)

        base, derivatives = jax.jit(all_columns)(r[0], r[1:])
        np.testing.assert_allclose(base, expected[0], atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(derivatives, expected[1:], atol=1e-12, rtol=1e-12)
        v = jnp.asarray(r[0])
        bar = jnp.sin(base)
        _, pullback = jax.vjp(interpolate, v)
        np.testing.assert_allclose(
            pullback(bar)[0], np.asarray(bar) @ weights, atol=1e-12, rtol=1e-12
        )


def test_regularized_quintic_and_invalid_grid():
    f = lambda x: (1.0 + 0.25 * x + (0.1 * x) ** 5) / (x * (x + 1))
    np.testing.assert_allclose(matrix(K, Q) @ f(K), f(Q), rtol=2e-13)
    for bad in [[], [0, 1], [2, 41], [2, 4, 3], [2, 3, 3], [2, 3.5], [2, np.nan]]:
        with pytest.raises(ValueError):
            matrix(K, bad)
    with pytest.raises(ValueError):
        matrix(K[::-1], Q)
    with pytest.raises(ValueError):
        matrix(K, Q, degree=4)
