"""Checks for multi-directional forward saves in adaptive integration."""

from pathlib import Path
import sys

import diffrax
import jax
import jax.numpy as jnp
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from abcmb.main import Model
from abcmb.utils.batching import jvp_stage
from abcmb.utils.fixediter_kvaerno5 import FixedIterKvaerno5
from abcmb.utils.indexed_save import IndexedForwardMode, _write


def test_masked_write():
    history = jnp.arange(15.0).reshape(3, 5)
    row = jnp.arange(5.0) - 1
    for index in (0, 2, 3):
        a, da = jax.jvp(lambda h, v: _write(h, index, v), (history, row), (history, row))
        expected = history.at[index].set(row, mode="drop")
        np.testing.assert_array_equal(a, expected)
        np.testing.assert_array_equal(da, expected)


def _batch(adjoint):
    solver = FixedIterKvaerno5(
        structure=(), schur_tails=((3, 9),), implicit_jvp=True, roll_chord=True
    )
    rates = jnp.geomspace(1.0, 25.0, 9)
    term = diffrax.ODETerm(lambda t, y, rate: -(1 + t) * rate * rates * y)

    def one(rate, start):
        result = diffrax.diffeqsolve(
            term, solver, start, 1.0, 0.12, jnp.arange(1.0, 10.0), rate,
            saveat=diffrax.SaveAt(ts=jnp.linspace(start, 1., 33)),
            stepsize_controller=diffrax.PIDController(rtol=1e-5, atol=1e-8),
            adjoint=adjoint(),
        )
        return result.ys, result.stats["num_steps"]

    return jax.vmap(jax.vmap(one))


def test_mixed_step_counts_and_moving_save_times():
    rates = jnp.array([[0.01, 0.1], [1.0, 3.0], [0.18, 0.79]])
    starts = jnp.linspace(-0.1, 0.1, 6).reshape(3, 2)
    directions = jnp.sin(jnp.arange(48.0).reshape(2, 4, 3, 2))

    def evaluate(adjoint):
        fn = _batch(adjoint)
        return jax.jit(lambda x, t, dx, dt: jvp_stage(fn, (x, t), (dx, dt)))(
            rates, starts, *directions
        )

    (y, steps), (dy, _) = evaluate(IndexedForwardMode)
    (ref, counts), (dref, _) = evaluate(diffrax.ForwardMode)
    assert steps.min() < steps.max()
    assert dy.shape == (4, 3, 2, 33, 9)
    assert np.isfinite(y).all() and np.isfinite(dy).all()
    np.testing.assert_array_equal(steps, counts)
    np.testing.assert_allclose(y, ref, atol=1.e-12, rtol=1.e-12)
    np.testing.assert_allclose(dy, dref, atol=1.e-11, rtol=1.e-11)


def test_invalid_configuration():
    with pytest.raises(ValueError, match="indexed_saves"):
        Model(indexed_saves=True, PE_solver="kvaerno5")
    with pytest.raises(ValueError, match="indexed_saves"):
        Model(indexed_saves=True, adjoint=diffrax.DirectAdjoint)
