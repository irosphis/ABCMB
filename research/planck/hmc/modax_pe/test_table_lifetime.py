"""Storage accounting and prefix identity checks on small, known inputs."""

import numpy as np
import pytest

from .table_lifetime import compare_arrays, footprint


def test_live_bound_and_clock_window():
    grid = dict(
        setup_s=0.1,
        storage="float32",
        table_bytes=144,
        master_table_bytes=288,
        schedule={"radials": 3},
        tiles=[[0, 1, 0, 7, 1], [1, 2, 3, 9, 3]],
    )
    report = dict(
        common_grid=grid,
        block=2,
        start=10.0,
        series=[
            dict(first_s=1, live_bytes=6, peak_bytes=12, end=11),
            dict(first_s=2, live_bytes=3, peak_bytes=18, end=13),
            dict(first_s=3, live_bytes=8, peak_bytes=24, end=15),
        ],
    )
    trace = np.array([[0, 100], [10, 10], [11, 11], [12, 12], [13, 10], [14, 99]])
    full = footprint(report, trace, 2)
    assert full["board_peak_MiB"] == 12 and full["allocator_peak_MiB"] == 18 / 2**20
    assert full["median_round_s"] == 1 and full["live_table_bound_bytes"] == 432
    grid.update(build_storage="cast per tile", largest_master_tile_bytes=216)
    assert footprint(report, trace, 2)["live_table_bound_bytes"] == 360
    grid["largest_master_tile_bytes"] = 72
    with pytest.raises(ValueError, match="largest"):
        footprint(report, trace, 2)


def test_compare_every_array_and_signed_zero(tmp_path):
    a, b = tmp_path / "left", tmp_path / "right"
    a.mkdir()
    b.mkdir()
    for dest, sign in ((a, 1.0), (b, -1.0)):
        np.savez(dest / "state.npz", p=np.array([sign * 0.0]), accepted=np.array([sign > 0]))
    out = compare_arrays(a, b, ["state.npz"])
    assert out["different"] == 2 and out["changed_decisions"] == 1
    assert out["sha256"][0] != out["sha256"][1]
    np.savez(b / "state.npz", p=np.array([0.0]))
    with pytest.raises(ValueError, match="Array set"):
        compare_arrays(a, b, ["state.npz"])
