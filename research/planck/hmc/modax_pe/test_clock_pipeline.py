"""Conformal time at redshift zero must follow ABCMB's endpoint convention."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest


def test_clock_endpoint_and_derivative():
    pytest.importorskip("modax")
    pytest.importorskip("abcmb")
    from abcmb.utils.interpolators import fast_interp_hermite

    from .shared_clock import today

    x = jnp.linspace(-33.0, 0.0, 10000)
    y = jnp.stack([jnp.exp(x), jnp.exp(x / 2.0)])
    dy = y * jnp.asarray([[1.0], [0.5]])
    v = jnp.stack([x, -2.0 * x])
    dv = jnp.stack([jnp.ones_like(x), -2.0 * jnp.ones_like(x)])
    actual, tangent = jax.jit(lambda a, b, c, d: jax.jvp(today, (a, b), (c, d)))(y, dy, v, dv)

    def original(z, dz):
        return jnp.stack(
            [fast_interp_hermite(0.0, -33.0, 0.0, t, u) for t, u in zip(z, dz, strict=True)]
        )

    np.testing.assert_allclose(actual, original(y, dy), rtol=2.0e-15)
    np.testing.assert_allclose(tangent, original(v, dv), rtol=2.0e-14, atol=1.0e-17)
    assert np.min(np.abs(np.asarray(actual - y[:, -1]))) > 1.0e-9
    with pytest.raises(ValueError, match="knots"):
        today(y[:, :100], dy[:, :100])
