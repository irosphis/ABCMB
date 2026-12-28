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


def test_local_cuda_factorization():
    """Exercise the CUDA path, including a pivot exchange and invalid inputs."""
    import pytest
    if jax.default_backend() != "gpu":
        pytest.skip("Local factorization requires a CUDA device")
    cp = pytest.importorskip("cupy")
    from research.planck.hmc.operator.trajectory_cuda import source

    rng = np.random.default_rng(196)
    nodes = 6
    fields = rng.normal(scale=0.2, size=(nodes, 11, SIZE))
    fields[:, 0, ::21] = 0.
    fields[:, 2, 20::21] = 0.
    fields[:, 2, -1] = 0.
    # Force an exact zero leading pivot of the Woodbury core at one node.
    fields[2] = 0.
    fields[2, 3:7, :4] = np.eye(4) / SCALE
    fields[2, 7:11, :4] = np.eye(4) - np.eye(4)[[1, 0, 2, 3]]
    initial = rng.normal(size=SIZE)
    matrices = [np.diag(a[0, 1:], -1) + np.diag(a[1]) + np.diag(a[2, :-1], 1)
                + a[3:7].T @ a[7:11] for a in fields]
    slopes = [matrices[0] @ initial]
    for i, row in enumerate(TAB.a_lower):
        base = initial + STEP*sum(w*f for w, f in zip(row, slopes, strict=True))
        matrix = matrices[min(i+1, 5)]
        slopes.append(np.linalg.solve(np.eye(SIZE) - SCALE*matrix, matrix@base))
    kernel = cp.RawKernel(source(TAB, local=True), "advance", options=("--std=c++17",))
    output = cp.empty((9, SIZE), dtype=cp.float64)

    def launch(data):
        bad = cp.zeros(1, dtype=cp.int32)
        kernel((1,), (128,), (cp.asarray(data), cp.asarray(initial), output,
                              np.float64(STEP), np.float64(SCALE), np.int32(0), np.int32(1), bad))
        return int(bad[0])

    assert launch(fields) == 0
    np.testing.assert_allclose(output[0].get(), base + SCALE*slopes[-1], rtol=2e-12, atol=2e-12)
    np.testing.assert_allclose(output[2:].get(), STEP*np.stack(slopes), rtol=2e-12, atol=2e-12)
    invalid = fields.copy()
    invalid[1, 1, 0] = 2./SCALE
    assert launch(invalid) == 1
    invalid = fields.copy()
    invalid[1, 0, 1:] = 1.
    assert launch(invalid) == 1
    invalid = fields.copy()
    invalid[2, 7:11, :4] = np.eye(4)
    assert launch(invalid) == 1
