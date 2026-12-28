"""The eight-row device layout must restore the four original Markov streams."""

import json

import numpy as np
import pytest

from .paired import check_control, positions, read


def test_baseline_and_alternative_differ_in_one_setting():
    opts = dict(compact=True, lu="fp64", max_steps=2048)
    base = dict(variant="compact", options=opts, kernel=dict(max_step=0.03))
    left = dict(name="modax", evolution=base, ode_precision="double")
    single = dict(base, options=dict(opts, lu="fp32"))
    full = dict(base, variant="full", options=dict(opts, compact=False))
    check_control(left, dict(left, evolution=single, ode_precision="single"))
    check_control(left, dict(left, evolution=full))
    with pytest.raises(ValueError, match="either"):
        check_control(left, dict(left, evolution=full, ode_precision="single"))
    with pytest.raises(ValueError, match="Unmatched"):
        check_control(left, dict(left, evolution=dict(full, kernel=dict(max_step=None))))
    with pytest.raises(ValueError, match="Unmatched"):
        check_control(left, dict(left, ode_precision="single"))
    with pytest.raises(ValueError, match="baseline"):
        check_control(dict(left, name="cuda"), dict(left, evolution=full))


def test_distinct_input_order_and_validation(tmp_path):
    sample = tmp_path / "input.npz"
    data = np.arange(12 * 4 * 27).reshape(12, 4, 27)
    stored = data[..., :3] * 0.1
    rounds = np.arange(12) * 16 + 528
    np.savez(sample, x=data, parts=stored, index=rounds)
    indices, x, recorded = positions(sample, 27, 8)
    np.testing.assert_array_equal(indices, rounds)
    np.testing.assert_array_equal(x[0, 4:], data[1])
    np.testing.assert_array_equal(x.reshape(data.shape), data)
    np.testing.assert_array_equal(recorded.reshape(stored.shape), stored)
    with pytest.raises(ValueError):
        positions(sample, 27, 7)
    np.savez(sample, x=data, parts=stored, index=rounds[::-1])
    with pytest.raises(ValueError):
        positions(sample, 27, 8)


def test_incomplete_or_duplicate_pair(tmp_path):
    header = tmp_path / "summary.json"
    header.write_text(json.dumps({"batch": 8, "series": [1, 2, 3]}))
    for i in (0, 1, 3):
        np.savez(tmp_path / f"batch_{i:04d}.npz", x=np.arange(8))
    with pytest.raises(ValueError, match="Incomplete"):
        read(tmp_path)
    header.write_text(json.dumps({"end": 1, "batch": 8, "series": [1, 2, 3]}))
    with pytest.raises(ValueError, match="order"):
        read(tmp_path)
