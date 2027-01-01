"""Check the actual scalar device indexing on the host, including final partial tiles."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from modax._target import cuda

from . import lane_saves as lanes, step_limit


@pytest.mark.parametrize(
    "rows,time,fields", [(1, 1, 7), (7, 9, 31), (9, 7, 31), (8, 8, 25), (19, 503, 31), (32, 503, 7)]
)
def test_restore_is_exact_inverse(monkeypatch, rows, time, fields):
    monkeypatch.setattr(cuda, "jit", lambda **kwargs: lambda fn: fn)
    store = lanes.build(2 * fields)
    reference = np.arange(rows * time * 2 * fields, dtype=np.float32).reshape(rows, time, 2, fields)
    output = np.full((rows, time * 2 * fields), np.nan, np.float32)
    for row in range(rows):
        for slot in range(time):
            store(row, slot, time, reference[row, slot].reshape(-1), output)
    assert np.isfinite(output).all()
    if rows >= 8 and time >= 8:
        np.testing.assert_array_equal(output[0, :8], reference[:8, 0, 0, 0])
    data = jnp.asarray(output.reshape(reference.shape))
    np.testing.assert_array_equal(jax.jit(lanes.restore)(data), reference)


def test_marker_and_incompatibilities(tmp_path, monkeypatch):
    path = tmp_path / "overlay"
    lanes.overlay(path)
    generated = path / "modax" / "_generated.py"
    monkeypatch.setattr(step_limit, "source", lambda: generated)
    descriptor = step_limit.describe()
    assert descriptor["lane_saves"] == 8 and "shared_steps" in descriptor
    text = generated.read_text()
    assert lanes.transform(lanes.transform(text, undo=True)) == text
    generated.write_text(text.replace("lane_write(i, 0", "lane_write(i, 1"))
    with pytest.raises(ValueError):
        step_limit.describe()
    with pytest.raises(ValueError):
        lanes.restore(jnp.zeros((8, 8, 1, 2)))


def test_lane_saves_only_for_marked_physical_responses():
    from .evolution import solve

    for controller in ("nominal", "weighted_response", "shared_response"):
        with pytest.raises(ValueError, match="shared-step"):
            solve([1.0, 2.0], 8, controller=controller, lane_output=True)


def test_extra_pair_uses_all_host_orders_and_flags_changed_bits():
    from .shared_force import ORDERS, lane_comparison, schedule

    for i, order in enumerate(ORDERS):
        seq = schedule(i, True)
        assert tuple(k for k in seq if k != "lanes") == order == schedule(i, False)
        assert seq.index("lanes") - seq.index("shared") == (1 if i % 2 == 0 else -1)
    h = jnp.zeros((5, 1, 1, 3, 4), jnp.float64)
    rest = jnp.asarray([[[0, 2, 0, 3]]]), jnp.ones((1, 1, 4, 7), dtype=jnp.int32)
    assert lane_comparison((h, *rest), (h, *rest))["exact"]
    test = h.at[3, 0, 0, 1, 2].set(-0.0)
    c = lane_comparison((h, *rest), (test, *rest))
    assert not c["exact"] and c["bitwise_changes"] == [0, 0, 0, 1, 0] and not any(c["max_abs"])
