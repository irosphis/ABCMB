"""The matching fixture and independent smooth-force checks."""

import numpy as np
import pytest
from .band_force import pairs, difference, validate, STEPS
from . import evolution


def test_fd_stencil():
    rng = np.random.default_rng(1415)
    x = rng.normal(size=27)
    scale = np.geomspace(0.001, 0.2, 27)
    for h in STEPS:
        shifted = pairs(x, scale, h).reshape(16, -1)
        np.testing.assert_allclose(shifted[12:], np.tile(x, (4, 1)))
        np.testing.assert_allclose((shifted[:12:2] + shifted[1:12:2]) / 2, x[None, :].repeat(6, 0))
        p = shifted[:12] ** 2
        scores = np.array([p[:, 0], p[:, 1], np.arange(12), p[:, 2:].sum(axis=1)]).T
        fd = difference(scores[::2], scores[1::2], h)
        np.testing.assert_allclose(fd, 2 * x[:6] * scale[:6], atol=3.0e-13)


def test_no_silent_failure():
    c = np.zeros((8, 4, 2509))
    p = np.ones((8, 4))
    grad = np.zeros((8, 27))
    flags = np.zeros((8, 164, 4))
    flags[..., 1] = 200
    flags[..., 3] = 500
    validate(c, p, grad, flags)
    flags[7, -1, 0] = 1
    with pytest.raises(ArithmeticError):
        validate(c, p, grad, flags)
    with pytest.raises(ValueError):
        evolution.solve([0.16], 1, controller="weighted_response")


def test_response_host_contract():
    import jax.numpy as jnp
    from .band_force import prepare_background

    rows = np.arange(48, dtype=np.float64).reshape(8, 6)

    def background(x, dual):
        assert dual
        return x, jnp.stack([x + i for i in range(4)]), jnp.stack([x + i for i in range(6)])

    def encode(z, dz):
        return jnp.concatenate([z[None], dz])

    cpu, prep, info = prepare_background(background, encode, rows)
    assert info["buffers"] == 1
    first = rows + 3
    physical, (z, dz, dp) = prep(cpu(first))
    assert physical.shape == (5, 8, 6)
    np.testing.assert_array_equal(z, first)
    np.testing.assert_array_equal(physical[0], first)
    np.testing.assert_array_equal(dz, physical[1:])
    np.testing.assert_array_equal(dp[5], first + 5)
