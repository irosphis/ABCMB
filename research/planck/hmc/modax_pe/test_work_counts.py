"""Check arithmetic lower bounds independently of timing."""

import numpy as np
import pytest

from .work_counts import count_lanes, floor


def test_floor_obeys_accepted_intervals():
    edges = np.array([-4.0, -3.0, -3.0, -2.0, 0.0])[:, None, None]
    w = np.array([[4, 1, 5], [0, 0, 0], [4, 0, 4], [8, 0, 8]], dtype=int)[None, None, :, :]
    assert floor(edges, w, 0.25)["mandatory"] == [4, 0, 4, 8]
    with pytest.raises(ValueError):
        floor(edges, w, 0.24)
    w[..., 2] += 1
    with pytest.raises(ValueError):
        floor(edges, w, 0.25)


def test_lanes_and_copies():
    values = np.array([[1, 2, 4, 8], [5, 3, 6, 1]])
    ordinary = count_lanes(values, 4)
    assert ordinary["warp_iterations"] == 8
    assert ordinary["lane_slots"] == 256
    assert ordinary["trajectory_attempts"] == 4 * values.sum()
    shorter = count_lanes(values, 4, prefix=2)
    assert shorter["trajectory_attempts"] == 4 * values.sum() - values[:, 2:].sum()
    assert shorter["lanes"] == 28
