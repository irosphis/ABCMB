"""Stage times are disjoint elapsed intervals. A hidden cost must never be added twice."""

import numpy as np
import pytest

from .attribution import difference, vector


def test_stage_accounting_with_different_apis():
    a = vector(dict(prepare_s=2.0, evolution_s=3.0, finish_s=4.0, score_s=0.2, total_s=9.1))
    b = vector(dict(evolution_s=1.0, projection_s=1.0, score_s=0.4, total_s=2.45))
    np.testing.assert_allclose(a, [2.0, 3.0, 3.8, 0.2, 0.1])
    np.testing.assert_allclose(b, [0, 1.0, 1.0, 0.4, 0.05])
    r = difference(np.stack([a, b]), np.stack([b, b]))
    assert r["faster_batches"] == 1
    assert r["stage_share_of_gap"]["score"] < 0
    np.testing.assert_allclose(sum(r["stage_share_of_gap"].values()), 1.0)
    np.testing.assert_allclose(r["seconds"], (9.1 - 2.45) / 2)


def test_pipeline_counts_only_visible_input_time():
    row = dict(
        host_s=1.5,
        wait_s=0.5,
        transfer_s=0.2,
        evolution_s=2.0,
        projection_s=3.0,
        score_s=0.1,
        interval_s=6.0,
    )
    a = vector(row, pipeline=True)
    np.testing.assert_allclose(a, [0.7, 2.0, 3.0, 0.1, 0.2])
    d = difference(a[None], a[None])
    assert d["stage_share_of_gap"] is None
    with pytest.raises(ArithmeticError):
        vector({**row, "interval_s": 5.0}, pipeline=True)
