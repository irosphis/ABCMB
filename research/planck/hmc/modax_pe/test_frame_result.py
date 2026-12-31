"""Verify one-step motion diagnostics and the transfer of a discarded frame."""

import json

import numpy as np
import pytest

from .active_frame import estimate
from .frame_replay import transferred
from .frame_result import jump_terms


def test_identity_and_units():
    rng = np.random.default_rng(5203)
    x, y, a, coin = rng.random((4, 24, 16))
    keep = coin < a
    z = np.where(keep, y, x)
    jump, report = jump_terms(x, y, z, a, keep, 2.0)
    np.testing.assert_allclose(jump, a * (x - y) ** 2 / 2)
    lag = np.mean((x - x.mean()) * (z - x.mean())) / x.var()
    assert sum(report["lag_parts"].values()) == pytest.approx(lag)
    assert report["realized_jump"]["mean"] == pytest.approx(np.mean((z - x) ** 2) / 2)
    with pytest.raises(AssertionError):
        jump_terms(x, y, z + 0.1, a, keep, 2.0)
    with pytest.raises(ValueError):
        jump_terms(x, y, z, a, keep, 0.0)


def test_transfer_uses_matched_map_and_sealed_prefix(tmp_path):
    a, b = tmp_path / "old", tmp_path / "new"
    for d in a, b:
        d.mkdir()
        np.savez(d / "metric.npz", origin=np.zeros((4, 27)), root=np.eye(27))
    x = np.random.default_rng(525).normal(size=(8, 4, 27))
    np.savez(b / "block_0000.npz", z=x)
    frame, record = estimate(b, 8, 8, 4)
    original = dict(
        names=list(range(27)),
        chains=4,
        blocks=12,
        block=8,
        dt=1.0,
        endpoint_lowE="SimAll table",
        center=[0] * 27,
        scales=[1] * 27,
        pilot_bank={"sha256": "match"},
    )
    info = dict(
        original,
        frame_rounds=8,
        completed=16,
        warm_frame=record,
        pilot_kicks=True,
        pipeline_rounds=True,
    )
    (b / "summary.json").write_text(json.dumps(info))
    f, metadata = transferred(a, b, original, 8, 16)
    np.testing.assert_array_equal(f.factor, frame.factor)
    assert metadata == record
    with pytest.raises(ValueError, match="adapt"):
        transferred(a, b, original, 8, 4)
    with pytest.raises(ValueError, match="bank"):
        transferred(a, b, dict(original, pilot_bank={"sha256": "other"}), 8, 16)
    with pytest.raises(ValueError, match="dt"):
        transferred(a, b, dict(original, dt=2.0), 8, 16)
    np.savez(b / "block_0000.npz", z=-x)
    with pytest.raises(ValueError, match="prefix"):
        transferred(a, b, original, 8, 16)


def test_matching_inputs_and_different_prefix_decisions(tmp_path):
    from .frame_replay import prefix_comparison

    names = ["Plik", "Commander", "SimAll", "prior"]
    for i, name in enumerate(("x", "y")):
        d = tmp_path / name
        d.mkdir()
        z = np.zeros((4, 27))
        np.savez(
            d / "initial.npz", x=z, z=z, template=z, c=np.zeros((4, 4, 10)), parts=np.zeros((4, 4))
        )
        moved = np.ones((8, 4), dtype=bool)
        moved[2, 1] = bool(i)
        np.savez(d / "block_0000.npz", accepted=moved, fg_accept=~moved, keys=z, p0=z)
    a = prefix_comparison(
        tmp_path / "x", tmp_path / "y", dict(block=8, chains=4, components=names), 8
    )
    assert a["changed"] == dict(accepted=1, fg_accept=1)
    assert a["first_changed_round"] == dict(accepted=3, fg_accept=3)
    assert a["initial_max_score_change"] == dict.fromkeys(names, 0.0)
