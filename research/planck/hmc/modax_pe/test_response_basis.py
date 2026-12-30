"""Check affine physical Jacobians and the batched small-matrix contraction."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from .pilot_kicks import fixed_pullback
from .response_basis import expand, verify


def test_all_six_scores_use_their_own_position_and_cross_terms():
    rng = np.random.default_rng(192)
    pilot = rng.normal(size=(16, 27))
    slope = rng.normal(size=(6, 6, 4, 11))
    offset = rng.normal(size=(6, 4, 11))

    def exact(x):
        return offset[:, None] + np.einsum("ba,adij->dbij", x[:, :6], slope)

    jac = exact(pilot)
    terms, info = expand(pilot, jac)
    np.testing.assert_allclose(terms[1:], slope, rtol=1e-10, atol=1e-13)
    verify(pilot, jac, terms, info)

    def physical(x):
        return x, jnp.zeros(len(x)), None, None

    def score(x, c):
        return jnp.sum(jnp.sin(c), axis=2) - 0.125 * jnp.sum(x**2, axis=1)[:, None]

    call = jax.jit(fixed_pullback(physical, score, center=info["center"]))
    z = rng.normal(size=(13, 27))
    c = rng.normal(size=(len(z), 4, 11))
    root = np.tril(rng.normal(size=(27, 27)))
    parts, _, rows, gradient = call(z, root, c, terms)
    x = z @ root.T
    # The third component is the discontinuous lowE slot and does not
    # contribute a smooth force, even for the differentiable test score.
    direct = -0.75 * x
    gc = np.cos(c)
    gc[:, 2] = 0.0
    direct[:, :6] += np.einsum("dbij,bij->bd", exact(x), gc)
    np.testing.assert_allclose(rows, x, atol=1e-13)
    np.testing.assert_allclose(parts, score(x, c), atol=1e-12)
    np.testing.assert_allclose(gradient, direct @ root, rtol=1e-11, atol=1e-11)
    terms[-1, -1, 2, 9] += 0.001
    with pytest.raises(ArithmeticError):
        verify(pilot, jac, terms, info)


def test_degenerate_pilot_does_not_fall_back_to_a_mean():
    rng = np.random.default_rng(193)
    x = rng.normal(size=(16, 27))
    d = rng.normal(size=(6, 16, 4, 11))
    x[:, 4] = x[:, 3] * 1.8
    with pytest.raises(ValueError, match="conditioned"):
        expand(x, d)
    x[:, 4] = 2.0
    with pytest.raises(ValueError, match="Constant"):
        expand(x, d)
    d[0, -1, 0, 1] = np.nan
    with pytest.raises(ValueError, match="finite"):
        expand(x, d)
