"""Check the conditional template transformation without Planck data."""

import jax
import jax.numpy as jnp
import numpy as np

from research.planck.hmc.foreground import (
    draw, linear, log_q, physical, split_templates, triangular_root,
)


def test_conditional_jacobian_and_density():
    x = jnp.array([31., .47, 5., 3.5])
    u = linear(x)
    np.testing.assert_allclose(physical(u), x, rtol=1.e-13)
    determinant = np.linalg.det(jax.jacfwd(linear)(x))
    np.testing.assert_allclose(determinant, np.sqrt(31.*5.), rtol=1.e-13)
    a = np.random.default_rng(446).normal(size=(4, 4))
    m = a@a.T+.2*np.eye(4)
    expected = np.log(determinant)-.5*u@m@u
    np.testing.assert_allclose(log_q(x, jnp.zeros(4), np.linalg.cholesky(m)), expected)


def test_split_design_uses_frequency_gains():
    rng = np.random.default_rng(799)
    t = rng.normal(size=(13, 4))
    groups = np.arange(13) % 5
    t[groups == 2, 1:] = 0.
    a = rng.normal(size=(13, 13))
    inv = a@a.T
    gains = rng.uniform(.97, 1.03, 5)
    ids, select, w, gram = split_templates(t, groups, inv)
    mix = gains[ids, None]*select
    full = t*gains[groups, None]
    np.testing.assert_allclose(mix.T@gram@mix, full.T@inv@full, atol=1.e-10)
    np.testing.assert_allclose(mix.T@w, full.T@inv, atol=1.e-10)
    lower = triangular_root(a)
    np.testing.assert_allclose(lower@lower.T, inv, atol=1.e-10)
    assert np.all(np.triu(lower, 1) == 0.)


def test_empty_batch_is_marked():
    # The caller must keep the previous point when all candidates fail.
    _, count = draw(jax.random.PRNGKey(13), jnp.array([10., 3., 4.]), jnp.eye(3),
                    jnp.full(3, 200.), jnp.full(3, 201.), 12)
    assert int(count) == 0
