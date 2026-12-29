"""Check the Bessel identity separately from interpolation errors of the tables."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import spherical_jn

from . import shared_sky, two_radials


@pytest.mark.parametrize("scale", [0.0, 0.71, 1.0])
def test_analytic_moment_and_derivative(scale):
    k = np.geomspace(0.0001, 0.65, 13)
    chi = np.geomspace(13900.0, 5.0, 27)
    x = (k[:, None] * chi[None, :])[:, None, :]
    ell = np.array([2, 4, 9, 14, 17, 22, 67])
    n = ell[None, :, None]
    y = spherical_jn(n, x)
    g = spherical_jn(n, x, derivative=True)
    # Independent expression for phi2 with j_{l+1}.
    high = spherical_jn(n + 1, x)
    quad = ((3 * n * (n - 1) - 2 * x * x) * y + 6 * x * high) / (2 * x * x)
    table = jnp.asarray(np.stack((y, g, quad), axis=2))
    normal = jnp.sqrt(3.0 / 8 * (ell + 2.0) * (ell + 1) * ell * (ell - 1))
    rng = np.random.default_rng(177)
    fields, dots = jnp.asarray(rng.normal(size=(2, 5, 2, 4, len(k), len(chi))))

    def full(a, s):
        return shared_sky.transfers(table, a, s, normal, k, chi)

    def reduced(a, s):
        return two_radials.transfers(table[:, :, :2], a, s, normal, ell, k, chi)

    for f in (full, reduced):
        assert f(fields, scale).shape == (5, 2, 2, len(ell), len(k))
    for a, b in zip(
        jax.jvp(full, (fields, scale), (dots, 0.35)),
        jax.jvp(reduced, (fields, scale), (dots, 0.35)),
        strict=True,
    ):
        np.testing.assert_allclose(a, b, atol=5.0e-13, rtol=5.0e-13)


def test_valid_count():
    with pytest.raises(ValueError):
        shared_sky.Schedule(radials=4)
