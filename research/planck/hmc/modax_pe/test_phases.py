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


@pytest.mark.parametrize("cols", [1, 5])
def test_mixed_precision_carry(monkeypatch, cols):
    """Trace full and reduced phases with the FP32 return type of the GPU solver."""
    pytest.importorskip("modax")
    from . import reader
    from .evolution import Options, solve

    def specialization(directions, stage_loop, fused, lu, compact, phase, *args):
        output = reader.READ if directions else reader.KEEP
        if phase is not None:
            active = reader.layout(phase, compact).active
            output = [i for i in output if i in active]
        return (directions + 1, len(output)), None

    def gpu(system, joint, t, params, table, rows, **kwargs):
        saved = jnp.zeros((*t.shape, *system), jnp.float32)
        stats = {
            k: jnp.ones(len(joint), jnp.int32)
            for k in ("accepted_steps", "rejected_steps", "loop_steps")
        }
        return joint.astype(jnp.float32)[:, None, :], saved, stats

    monkeypatch.setattr(reader, "_specialization", specialization)
    monkeypatch.setattr(reader, "_run", gpu)
    opts = Options(
        scan_phases=True,
        compact=True,
        drop_frozen=True,
        split_quotients=True,
        max_directions_per_thread=1,
        lu="fp32",
    )
    with jax.enable_x64():
        fn = solve(np.geomspace(1.0e-5, 4.0, 200), 8, opts)
        table, start, initial, saves = [
            jax.ShapeDtypeStruct((cols, 8, *dims), jnp.float64)
            for dims in [(10254, 64), (200,), (200, 103), (500,)]
        ]
        result, status, work = jax.eval_shape(fn, table, start, start, initial, saves)
    assert result.shape == (cols, 8, 200, 500, len(reader.KEEP))
    assert result.dtype == jnp.float64
    assert status.shape == (8, 200, 4)
    assert work.shape == (8, 200, 4, 3)
