"""Contracts for the stored Planck derivative controls. No GPU or data installation."""

from pathlib import Path

import numpy as np
import pytest

from .compare_forces import compare
from .force_pairs import batches


def test_stride_preserves_pairs_and_chain_ids(tmp_path: Path):
    p = tmp_path / "positions.npz"
    x = np.arange(96 * 4 * 27).reshape(96, 4, 27)
    f = x[:, :, 1:4]
    ids = np.arange(96) * 16 + 528
    np.savez(p, x=x, index=ids, parts=f)
    for stride in (1, 2, 4, 8):
        rounds, rows, recorded = batches(p, list(range(27)), stride)
        i = np.arange(96).reshape(-1, 2)[::stride].ravel()
        np.testing.assert_array_equal(rounds, ids[i])
        np.testing.assert_array_equal(rows.reshape(-1, 4, 27), x[i])
        np.testing.assert_array_equal(recorded.reshape(-1, 4, 3), f[i])
    with pytest.raises(ValueError):
        batches(p, list(range(27)), 7)


def example():
    x = np.random.default_rng(20).normal(size=(48, 27))
    return dict(
        rows=x,
        recorded=np.zeros((48, 3)),
        parts=np.zeros((48, 4)),
        grad=x,
        secant=np.zeros_like(x),
        bins=np.zeros((48, 28), dtype=int),
        c=np.zeros((48, 4, 2509)),
        jac=np.ones((6, 8, 4, 2509)),
    )


def test_common_offset_and_one_changed_direction():
    a = example()
    b = {k: v.copy() for k, v in a.items()}
    b["parts"][:, 0] = 10000
    b["grad"][:, 1] += 2
    b["secant"][:, 1] -= 2
    b["bins"][3, 4] += 1
    b["c"][5, 3, 88] = 1.0
    b["jac"][1, 3, 3, 2:] = 1.5
    s = compare(a, b, [str(k) for k in range(27)], np.ones(27))
    np.testing.assert_allclose(
        s["smooth"]["displacement"]["max"], 2 * np.std(a["rows"][:, 1], ddof=1)
    )
    assert s["guided"]["displacement"]["max"] < 1.0e-12
    assert s["changed_rows"] == s["changed_bins"] == s["largest_jump"] == 1
    assert s["reweighting"]["changed_simall"] == 0
    assert s["reweighting"]["parameters"]["9"]["shift_in_sd"] == 0
    np.testing.assert_allclose(s["max_abs_Dl_uK2"], [0.0, 0.0, 0.0, 88 * 89 / (2 * np.pi)])
    np.testing.assert_allclose(s["first_eight_max_relative_jacobian"][1], [0.0, 0.0, 0.5])


def test_reject_inconsistent_scores():
    a, b = example(), example()
    b["parts"][1, 2] += 1
    with pytest.raises(ArithmeticError, match="lowE"):
        compare(a, b, [str(k) for k in range(27)], np.ones(27))
    b["rows"][4, 1] += 0.1
    with pytest.raises(AssertionError):
        compare(a, b, [str(k) for k in range(27)], np.ones(27))


def test_early_logs_match_only_the_original_behavior():
    from .compare_forces import common_options

    old = dict(max_steps=2048, rate=512, split_quotients=False, lu="fp64")
    new = dict(
        old,
        lu="fp32",
        split_quotients=True,
        time_axis="log",
        early_system=False,
        quiet_prefix=[],
        sensitivity_budget=0,
        save_windows=[],
        normalize_growth=False,
    )
    assert common_options(old) == common_options(new)
    for key, change in dict(
        early_system=True,
        time_axis="radiation",
        normalize_growth=True,
        sensitivity_budget=330,
        save_windows=[[20]],
        quiet_prefix=[1],
        rate=1024,
        new_method="other",
    ).items():
        assert common_options(old) != common_options({**new, key: change})
    assert "time_axis" not in old
