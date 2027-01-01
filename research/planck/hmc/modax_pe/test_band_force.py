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
