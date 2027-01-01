"""Check all four directional columns without using derivatives to form the reference."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from . import source_moments, source_response
from .packed_trial import order, summary


def example():
    rng = np.random.default_rng(64)
    y = rng.normal(0.0, 0.1, (5, 2, 3, 6, 25))
    b = rng.normal(0.0, 0.05, (5, 2, 6, 34))
    b[0, ..., 0] = np.arange(-5, 1)
    b[0, ..., 10:12] += 0.4
    b[0, ..., 33] = 0.2
    k = np.array([0.14, 0.23, 0.36])
    cut = rng.normal(0.0, 0.2, (5, 2, 3))
    cut[0] = np.array([-5.5, -2.5, 0.5])
    return tuple(map(jnp.asarray, (y, b, k, cut)))


def test_all_response_directions():
    y, b, k, cut = example()
    result = jax.jit(source_response.contract)(y, b, k, cut)
    assert result.shape == (5, 2, 3, 6, 5)

    @jax.jit
    def displaced(i, h):
        return source_moments.dense(
            y[:1] + h * y[i], b[0] + h * b[i], k, cut[:1] + h * cut[i]
        )[0]

    np.testing.assert_allclose(result[0], displaced(1, 0.0), atol=5e-14, rtol=5e-14)
    np.testing.assert_array_equal(result[..., -1, :4], 0)
    assert np.all(np.linalg.norm(result[..., -1, 4], axis=(1, 2)) > 0)
    for i in range(1, 5):
        for h in (1.0e-3, 1.0e-4, 1.0e-5):
            # The metric response contains k^-4 terms. Cancel the O(h^2)
            # central difference error before comparing small components.
            near = displaced(i, h) - displaced(i, -h)
            far = displaced(i, 2 * h) - displaced(i, -2 * h)
            fd = (8 * near - far) / (12 * h)
            np.testing.assert_allclose(result[i], fd, rtol=1e-7, atol=2e-9)


def test_fixed_gate_and_input_guards():
    y, b, k, cut = example()
    edge = cut.at[0, :, 1].set(-2.0)
    gate_only = source_response.contract(y.at[1:].set(0), b.at[1:].set(0), k, edge)
    np.testing.assert_array_equal(gate_only[1:], 0)
    np.testing.assert_allclose(
        gate_only[0, 0, 1, 3], source_moments.scalar(k[1], False, y[0, 0, 1, 3], b[0, 0, 3])
    )
    for args in (
        (y[:-1], b, k, cut),
        (y, b[..., :-1], k, cut),
        (y, b, k.astype(jnp.float32), cut),
        (y, b, k, cut[:1]),
    ):
        with pytest.raises(ValueError, match="matching moment"):
            source_response.contract(*args)


def test_reduced_arm_labels():
    arms = ("packed", "sources")
    calls = {}
    for i in range(6):
        calls[str(i)] = dict(
            order=order(i, arms), evolution_s=0.8,
            timings_s={"packed": [0.3, 0.3], "sources": [0.2, 0.2]},
            checks=dict(jacobian_relative=[0.0] * 6, cosmology_relative=0.0, simall_changes=0),
        )
    result = summary(calls, arms)
    assert result["packed_s"] == pytest.approx(0.3)
    assert result["sources_s"] == pytest.approx(0.2)
    assert result["ode_plus_projection_ratio"] == pytest.approx(1.1)
    with pytest.raises(ValueError):
        summary(calls)
