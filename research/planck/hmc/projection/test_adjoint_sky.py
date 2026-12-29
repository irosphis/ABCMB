"""Unit tests for the interface between directional histories and a row-wise scalar loss."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from .adjoint_sky import contract, projected_force


def test_optical_pullback_and_parametric_term():
    def physical(x):
        # A moving scale, a two-channel signal with four physical directions
        # and a lensing term depending on all six physical coordinates.
        field = jnp.stack((x[:, :4] ** 2, jnp.sin(x[:, :4])), axis=1)
        return field, x[:, 3] ** 3, jnp.stack((x[:, :6].sum(-1), x[:, 4] * x[:, 5]), 1)

    def sky(fields, s, power):
        return fields.sum(-1) * s[:, None] + power**2

    def objective(x, c):
        return jnp.sum(x**2, axis=-1) * 0.1 + jnp.sum(jnp.sin(c), axis=-1) * x[:, 6]

    def force(x, c):
        def loss(x, c):
            return objective(x, c).sum()

        gx, gc = jax.grad(loss, (0, 1))(x, c)
        return objective(x, c), gx, gc

    def loss(x):
        return objective(x, sky(*physical(x))).sum()

    x = jnp.linspace(-0.91, 1.45, 4 * 27).reshape(4, 27)
    seeds = jnp.tile(jnp.eye(27, dtype=x.dtype)[:6, None, :], (1, len(x), 1))
    primals, matvec = jax.linearize(physical, x)
    a, b, c = jax.vmap(matvec)(seeds)
    c_out, parts, g = jax.jit(
        lambda r, a, b, c: projected_force(sky, force, r, physical(r), (a, b, c))
    )(x, a[:4], b[:4], c)
    np.testing.assert_allclose(c_out, sky(*primals), rtol=1e-6)
    np.testing.assert_allclose(parts, objective(x, c_out), rtol=1e-6)
    np.testing.assert_allclose(g, jax.grad(loss)(x), rtol=1e-5, atol=1e-5)
    with pytest.raises(ValueError):
        contract((a[:3],), (primals[0],))


def test_mismatched_cotangents():
    d = jnp.ones((4, 3, 2))
    with pytest.raises(ValueError):
        contract((d,), ())
    with pytest.raises(ValueError):
        contract((d,), (jnp.ones((3, 4)),))
