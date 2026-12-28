"""The four-channel solve must include frozen columns, with their tangents."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from research.planck.hmc.operator.feedback import Feedback, apply, solve
from research.planck.hmc.operator.feedback_step import factor, substitute


@pytest.mark.parametrize("method", ["direct", "parallel", "factored"])
@pytest.mark.parametrize("fluid", [False, True])
def test_four_channels_with_arbitrary_incoming_columns(fluid, method):
    n = 29
    rng = np.random.default_rng(42)
    src = np.array([6, 7, 8, 10, 11, 12, 14, 15, 16])
    dest = np.array([26, 27, 28])
    indices = src, dest
    frozen_rows = src if fluid else dest

    def draw(*shape):
        return jnp.asarray(rng.normal(size=shape))

    def compare(a, rhs, scale):
        a = Feedback(
            a.lower.at[frozen_rows].set(0.).at[0].set(0.),
            a.diagonal.at[frozen_rows].set(0.),
            a.upper.at[frozen_rows].set(0.).at[-1].set(0.),
            a.response.at[frozen_rows].set(0.),
            a.channels,
            a.frozen if fluid else jnp.zeros_like(a.frozen),
        )
        full = (jnp.diag(a.lower[1:], -1) + jnp.diag(a.diagonal) + jnp.diag(a.upper[:-1], 1)
                + a.response @ a.channels).at[dest[:, None], src].add(a.frozen)
        if method == "factored":
            result = substitute(factor(a, scale, indices), rhs, indices)
        else:
            result = solve(a, scale, rhs, indices, parallel=method == "parallel")
        return (result, jnp.linalg.solve(jnp.eye(n) - scale*full, rhs),
                apply(a, rhs, indices), full @ rhs)

    def generate():
        return Feedback(draw(n), draw(n), draw(n), draw(n, 4), draw(4, n), draw(3, 9))

    args = (generate(), draw(n, 5), 0.015)
    tangent = (generate(), draw(n, 5), 0.002)
    for actual, expected, applied, product in jax.jvp(compare, args, tangent):
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(applied, product, rtol=1e-12, atol=1e-12)
