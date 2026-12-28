"""Compare two full replay steps and an incoming-state derivative to dense solves."""

import jax
import jax.numpy as jnp
import numpy as np

from research.planck.hmc.operator.feedback import Feedback
from research.planck.hmc.operator.feedback_step import factor
from research.planck.hmc.operator.trajectory import pack, replay, SIZE, SCALE, STEP, TAB


def test_replay_step_with_physical_layout():
    rng = np.random.default_rng(881)
    coeff, matrices = [], []
    indices = np.arange(9), np.arange(100, 103)
    for _ in range(12):
        lower, diag, upper = rng.normal(scale=0.2, size=(3, SIZE))
        lower[::17] = 0.
        upper[16::17] = 0.
        upper[-1] = 0.
        u, v = rng.normal(scale=0.1, size=(2, SIZE, 4))
        a = Feedback(*map(jnp.asarray, (lower, diag, upper, u, v.T, np.zeros((3, 9)))))
        coeff.append(pack(a, factor(a, SCALE, indices)))
        matrices.append(np.diag(lower[1:], -1) + np.diag(diag) + np.diag(upper[:-1], 1) + u@v.T)
    tables = jnp.stack(coeff).reshape(2, 1, 6, 26, SIZE)
    init, tangent = jnp.asarray(rng.normal(size=(2, 1, SIZE)))
    actual, derivative = jax.jvp(lambda y: replay(tables, y), (init,), (tangent,))
    y = np.stack([init[0], tangent[0]], axis=1)
    for i in range(2):
        block = matrices[i*6:(i+1)*6]
        slopes = [block[0] @ y]
        for j, row in enumerate(TAB.a_lower):
            base = y + STEP*sum(c*f for c, f in zip(row, slopes, strict=True))
            a = block[min(j+1, 5)]
            slopes.append(np.linalg.solve(np.eye(SIZE) - SCALE*a, a@base))
        y = base + SCALE*slopes[-1]
        increments = STEP*np.stack(slopes)
        for col, result in enumerate((actual, derivative)):
            np.testing.assert_allclose(result[i, 0, 0], y[:, col], atol=2e-12, rtol=2e-12)
            np.testing.assert_allclose(result[i, 0, 2:], increments[..., col], atol=2e-12, rtol=2e-12)
