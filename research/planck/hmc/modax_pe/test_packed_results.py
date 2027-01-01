"""Recover aggregate statistics independently from a physical trial."""

import numpy as np
import pytest

from .packed_results import SCORES, inspect_width, rescore
from .response_width import counts


def test_rescoring_requires_the_correct_arm_and_each_batch():
    errors = [1e-12] * 4
    saved = dict(
        count=48,
        components=SCORES,
        max_abs=errors,
        files={f"packed/standard_{i:03d}.npz": dict(n=8, max_abs=errors) for i in range(6)},
    )
    assert rescore(saved, "standard") == errors
    with pytest.raises(ValueError):
        rescore(saved, "packed")
    saved["files"]["packed/standard_001.npz"]["max_abs"] = [1e-5] * 4
    with pytest.raises(ArithmeticError):
        rescore(saved, "standard")


def test_width_accounting_requires_matching_warp_work_and_output():
    work = np.zeros((6, 8, 164, 4, 7), dtype=np.int32)
    work[..., 2] = 10
    work[..., 5] = 5
    widths = ["eight", "sixteen"]
    groups = []
    for i in range(3):
        pair = widths[::-1] if i % 2 else widths
        group = dict(
            order=pair + pair[::-1],
            exact=True,
            seconds=dict(eight=[2, 4], sixteen=[2, 2]),
            history_sha256={w: [str(2 * i), str(2 * i + 1)] for w in widths},
        )
        for label, n in zip(widths, (8, 16), strict=True):
            group[label] = counts(np.concatenate(work[2 * i : 2 * i + 2]), n)
        groups.append(group)
    result = dict(groups=groups, first_s={}, preflight={}, mean_s=dict(eight=3, sixteen=2))
    report = inspect_width(result, work)
    assert report["ratio"] == 1.5
    assert report["relative_slots"] == 1
    assert report["exact"]
    result["groups"][2]["history_sha256"]["sixteen"][1] = "changed"
    assert not inspect_width(result, work)["exact"]
    work[5, 0, 0, 0, 2] += 1
    with pytest.raises(ValueError, match="counts"):
        inspect_width(result, work)
