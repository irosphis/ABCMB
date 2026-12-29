"""Check persisted fused scores against their synchronized staged reference."""

import numpy as np

from .compare_disco import records
from .compare_forces import forces
from .score_pipeline import check


def summarize(record, reference, folder, label, staged, scales):
    """Count pipeline fill and drain. The independent replay is outside the timed loop."""
    stage = record["overlap"]
    rows = stage["records"]
    n = len(rows)
    dual = label == "dual"
    if (
        n != reference["batches"]
        or len(record["comparisons"]) != n
        or not record["start"] < record["warm"] < record["end"]
    ):
        raise ValueError("Incomplete integrated calls")
    wall = stage["wall_s"]
    series = {}
    for key in ("host", "device", "call", "wait", "interval"):
        values = np.asarray([r[key + "_s"] for r in rows])
        if not np.all(np.isfinite(values)) or np.any(values < 0.0):
            raise ArithmeticError("Invalid synchronized interval")
        series[key] = values
    if (
        wall < series["interval"].sum() - 1e-5
        or wall > record["end"] - record["warm"] + 1e-4
        or np.any(series["call"] > series["device"] + 1e-5)
        or np.any(abs(series["wait"] + series["device"] - series["interval"]) > 1e-5)
        or any(
            a["gpu_end"] > b["gpu_begin"] or a["host_end"] > b["host_begin"]
            for a, b in zip(rows[:-1], rows[1:], strict=True)
        )
    ):
        raise ArithmeticError("Invalid integrated overlap accounting")
    fields = ["c", "parts", "stats", "grad"] if dual else ["c", "parts", "stats"]
    saved = records(
        folder,
        [f"integrated_{label}_{i:03d}" for i in range(n)],
        [*fields, "rows", "recorded", "valid"],
    )
    for key in ("rows", "recorded"):
        np.testing.assert_array_equal(saved[key], staged[key])
    if saved["rows"].shape != (8 * n, 27):
        raise ValueError("Unexpected comparison size")
    for i, delta in enumerate(record["comparisons"]):
        sl = slice(8 * i, 8 * i + 8)
        diff = check(
            saved["rows"][sl],
            {k: staged[k][sl] for k in fields},
            {k: saved[k][sl] for k in [*fields, "valid"]},
        )
        if diff.keys() != delta.keys():
            raise ValueError("Incomplete saved comparison")
        for k, v in diff.items():
            np.testing.assert_allclose(v, delta[k], rtol=1e-10, atol=1e-15)
    output = dict(
        first_call_s=record["first_s"],
        batches=n,
        wall_s=wall,
        seconds_per_batch=wall / n,
        rows_per_second=8 * n / wall,
        means={k: float(np.mean(v)) for k, v in series.items()},
        staged_over_integrated=reference["wall_s"] / wall,
        max_component_changes=np.max(
            [r["component_max"] for r in record["comparisons"]], axis=0
        ).tolist(),
        lowe_changes=sum(r["lowe_changes"] for r in record["comparisons"]),
        changed_mode_counters=sum(r["changed_mode_counters"] for r in record["comparisons"]),
        max_abs_cl=max(r["c"] for r in record["comparisons"]),
    )
    if dual:
        x = saved["rows"]
        output["smooth"] = forces(
            staged["grad"], saved["grad"], scales, (x - x.mean(0)) / np.sqrt(len(x) - 1)
        )
    return output
