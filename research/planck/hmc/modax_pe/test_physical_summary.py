"""Validate serial-queue timing bounds, overlapping clocks and missing instrumentation."""

import pytest

from .physical_summary import check_block_timing, resource_limits


def report():
    return dict(
        producer_total_s=8.0,
        active_blocks_s=10.0,
        visible_host_s=3.0,
        wall_s=15.0,
        pilot_derivative_first_s=6.0,
        passes_cuts=True,
        min_ess_bulk=50,
        min_ess_tail=25,
        rounds=20,
        chains=5,
    )


def test_queue_limit_and_first_use():
    r = report()
    check_block_timing({"end_s": [5, 10], "block_work_s": [[5, 4, 1], [5, 4, 2]]}, r)
    (result,) = resource_limits({"sample": r})
    assert result["active_rate_bound_fixed_host"] == 10 / 8
    assert result["wall_rate_bound_fixed_host"] == 15 / 13
    assert result["first_use_rate_bound_fixed_host"] == 21 / 19
    assert result["first_use_rate_bound_free_blocks"] == 21 / 11
    assert result["minimum_host_rate_factor_for_double_first_use"] is None
    assert result["unexposed_producer_lower_s"] == 5
    assert result["min_bulk_per_attempt"] == 0.5
    assert result["min_tail_per_attempt"] == 0.25
    r.update(wall_s=10, pilot_derivative_first_s=0)
    (value,) = resource_limits({"none": r})
    assert value["first_use_rate_bound_free_blocks"] is None
    assert value["minimum_host_rate_factor_for_double_first_use"] == 1.6


def test_crossing_job_and_missing_telemetry():
    r = report()
    inherited = {"end_s": [5, 10], "block_work_s": [[5, 2, 1], [5, 6, 2]]}
    with pytest.raises(ValueError, match="exceeds"):
        check_block_timing(inherited, r)
    r["pipeline_blocks"] = "measure"
    check_block_timing(inherited, r)
    assert not list(
        resource_limits({"carried": r, "untimed": dict(report(), producer_total_s=None)})
    )
    with pytest.raises(ValueError, match="total"):
        check_block_timing(inherited, dict(r, visible_host_s=2))


@pytest.mark.parametrize("bad", [0.0, 10.4, float("nan")])
def test_reject_inconsistent_telemetry(bad):
    with pytest.raises(ValueError):
        list(resource_limits({"bad": dict(report(), producer_total_s=bad)}))


def test_live_fit_checks_hashes_and_identical_physical_starts(tmp_path):
    from .physical_summary import live_coordinates
    from hashlib import sha256
    import numpy as np

    def digest(x):
        return sha256(x.tobytes()).hexdigest()

    records = {}
    for i, key in enumerate(("core", "livepool")):
        f = tmp_path / key
        f.mkdir()
        scale = np.arange(1.0, 28.0)
        eye = np.eye(27)
        x = np.stack((scale, -scale))
        transform = eye * (1.0 + i * 1.0e-7)
        offset = np.linalg.solve(transform, (-x).T).T.copy()
        metrics = dict(
            root=transform,
            origin=offset,
            scale=scale,
            x=x,
            shift=x,
            pilot_mean=scale * 0,
            pilot_root=eye,
            eigen=np.ones(27),
        )
        records[key] = dict(chains=2, metric_sha256=digest(transform), origin_sha256=digest(offset))
        np.savez(f / "metric.npz", **metrics)
    result = live_coordinates(tmp_path, records)
    assert result["same_pilot_inputs"] and not result["same_root"] and not result["same_origin"]
    assert result["coordinate_operator_norm"] == pytest.approx(1e-7, abs=1e-15)
    np.savez(f / "metric.npz", **dict(metrics, x=x + 1.0e-6))
    with pytest.raises(ValueError, match="starting inputs"):
        live_coordinates(tmp_path, records)
    np.savez(f / "metric.npz", **dict(metrics, root=eye))
    with pytest.raises(ValueError, match="digest"):
        live_coordinates(tmp_path, records)


def test_build_cost_is_not_lost_or_double_counted():
    import json
    from pathlib import Path
    from .physical_summary import image_build_charge

    folder = Path(__file__).resolve().parent
    cold, reused = (
        json.loads((folder / name).read_text()) for name in ("sss-cold.json", "sss-prebuild.json")
    )
    result = dict(offline_images=dict(cold=cold, reused=reused, verified_slots=[1, 2, 3]))
    cost = image_build_charge(result, "frame")
    assert cost == pytest.approx(176.21670555)
    assert image_build_charge({}, "opacity") == 0.0
    for record, name in [(result, "other"), ({}, "combined")]:
        with pytest.raises(ValueError):
            image_build_charge(record, name)
    reused["images"][1]["sha256"] = "different"
    with pytest.raises(ValueError):
        image_build_charge(result, "combined")
    r = dict(report(), offline_build_s=3.0)
    limits = next(resource_limits({"trial": r}))
    assert limits["first_use_rate_bound_fixed_host"] == 24 / 22
    assert limits["wall_rate_bound_fixed_host"] == 15 / 13
    assert limits["active_rate_bound_fixed_host"] == 10 / 8


def test_sampling_windows_exclude_setup_and_gaps():
    import numpy as np
    from .physical_summary import device_activity

    trace = np.array([[i, i + 1, i * 5, 1300, 5000] for i in range(10)], float)
    spans = np.array([[0.0, 1.0], [2.0, 4.0], [6.0, 9.0]])
    result = device_activity(trace, spans, 8, 8)
    assert result["board_samples"] == 5
    assert result["board_busy_percent"] == 26
    assert result["board_retained_peak_mib"] == 9
    for bad in (trace[::-1], trace[:6]):
        with pytest.raises(ValueError):
            device_activity(bad, spans, 8, 8)
