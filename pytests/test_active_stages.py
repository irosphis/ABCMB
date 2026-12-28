"""The frozen slopes can carry nonzero incoming right-hand sides."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from research.planck.hmc.operator.active import reduced_solve


@pytest.mark.parametrize("size", [7, 34, 85, 100])
def test_active_implicit_rows_and_jvp(size):
    rng = np.random.default_rng(size)
    active = np.sort(rng.choice(103, size=size, replace=False))
    rows = jnp.asarray(rng.normal(scale=0.01, size=(2, size, 103)))
    rhs = jnp.asarray(rng.normal(size=(2, 103, 4)))
    tangent = jnp.asarray(rng.normal(scale=0.01, size=rows.shape))

    def solve(a, b, reduced):
        matrix = jnp.broadcast_to(jnp.eye(103), (2, 103, 103)).at[:, active].add(a)
        if reduced:
            return reduced_solve(matrix, b, active)
        return jnp.linalg.solve(matrix, b)

    def compare(short):
        return jax.jvp(lambda x, y: solve(x, y, short), (rows, rhs), (tangent, -rhs))

    for actual, full in zip(compare(True), compare(False)):
        np.testing.assert_allclose(actual, full, rtol=2.e-12, atol=2.e-12)
