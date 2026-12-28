"""Check the changing phase layout and barrier independently of the ODE solver."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest


def test_phase_scan_preserves_output_and_work():
    pytest.importorskip("modax")
    from .evolution import _phases
    from .scaling import executable

    dims = (2, 5)
    values = jnp.arange(30, dtype=jnp.float32).reshape(*dims, 3)
    state = (values, jnp.zeros_like(values), jnp.zeros(dims, jnp.int32), values[..., 0] > 0)

    def step(phase, carry):
        # The real scalar RHS uses Python control flow and distinct shapes
        # after the last two switches. This must be resolved at trace time.
        y, history, count, valid = carry
        width = 3 if phase < 2 else 2 if phase == 2 else 1
        trial = y.at[..., :width].add(phase + 1)
        count = count + width
        work = jnp.stack((count, count - width, jnp.full_like(count, phase)), -1)
        return (trial, history + trial, count, valid & (count < 10)), work

    expected = _phases(step, state, 4, False)
    lowered = jax.jit(lambda x: _phases(step, x, 4, True))
    program, fields = executable(lowered, (state,))
    actual = program(state)
    assert actual[1].shape == (*dims, 4, 3)
    assert fields["prepare_s"] >= 0
    for a, b in zip(jax.tree.leaves(expected), jax.tree.leaves(actual), strict=True):
        np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(actual[1][0, 0, :, 0], [3, 6, 8, 9])
    np.testing.assert_array_equal(actual[1][0, 0, :, 2], np.arange(4))
    assert not bool(actual[0][-1][0, 0])
