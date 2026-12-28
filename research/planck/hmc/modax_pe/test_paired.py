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
    reduced = dict(base, variant="reduced", options=dict(opts, drop_frozen=True))
    check_control(left, dict(left, evolution=reduced))
    with pytest.raises(ValueError, match="one factor"):
        check_control(left, dict(left, evolution=full, ode_precision="single"))
    with pytest.raises(ValueError, match="Unmatched"):
        check_control(left, dict(left, evolution=dict(full, kernel=dict(max_step=None))))
    with pytest.raises(ValueError, match="Unmatched"):
        check_control(left, dict(left, ode_precision="single"))
    with pytest.raises(ValueError, match="baseline"):
        check_control(dict(left, name="cuda"), dict(left, evolution=full))


def test_late_equations_are_selected_once_on_independent_positions():
    from .select_reader import select

    header = dict(
        name="modax",
        names=["dummy"],
        projection={},
        input_sha256="same",
        atomic_rates=True,
        device="test",
        batch=2,
        ode_precision="double",
        rounds=[1, 2, 3],
        evolution=dict(variant="compact", options=dict(compact=True, lu="fp64", drop_frozen=False)),
        series=[dict(total_s=2.0)] * 3,
    )
    opts = dict(header["evolution"]["options"], drop_frozen=True)
    alt = dict(
        header,
        evolution=dict(variant="reduced", options=opts),
        series=[dict(total_s=v) for v in (5.0, 6.0, 1.8)],
    )
    base = dict(
        x=np.arange(24).reshape(3, 2, 4), recorded=np.zeros((3, 2, 3)), parts=np.zeros((3, 2, 4))
    )
    candidate = dict(base, parts=base["parts"].copy())

    def test():
        return select(header, base, alt, candidate, expected=6)["selected"]

    assert test() == "reduced"
    candidate["parts"][0, 0, 0] = 0.0011
    assert test() == "compact"
    candidate["parts"][0, 0, 0] = 0.0003
    candidate["parts"][0, 0, 2] = 1.0e-5
    assert test() == "compact"
    candidate["parts"][0, 0, 2] = 0.0
    alt["series"][2]["total_s"] = 2.1
    assert test() == "compact"
    alt["device"] = "other"
    with pytest.raises(ValueError, match="Mismatched device"):
        test()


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
