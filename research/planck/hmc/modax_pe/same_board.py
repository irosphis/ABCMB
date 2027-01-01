"""Time the 48-row live sensitivity study and conditional DISCO on one board."""

from pathlib import Path

import numpy as np
from reference.cost import telemetry

from . import band_force_report as band
from .optics_record import ratio
from .residual_record import read


def monitor(samples, spans):
    """Count each telemetry sample at most once. The peak can undershoot the true peak."""
    active = np.zeros(len(samples), dtype=bool)
    for a, b in spans:
        if not np.isfinite([a, b]).all() or not b > a:
            raise ValueError("Invalid observation interval")
        active |= (samples[:, 0] >= a) & (samples[:, 0] <= b)
    if not active.any():
        raise ValueError("Missing hardware trace")
    measured = samples[active]
    return dict(
        samples=len(measured),
        peak_MiB=int(measured[:, 1].max()),
        clock_MHz=np.quantile(measured[:, 3], [0.1, 0.5, 0.9]).tolist(),
        median_busy_pct=float(np.median(measured[:, 2])),
    )


def timing(live, reference, samples, *, skip=2):
    tables, windows = {}, {}
    arms = ("all", "passive", "shared", "lanes")
    for method in arms:
        costs, frame = [], []
        for item in live[skip:]:
            stage = item["response_comparison"]
            base = method in ("all", "passive")
            projection = stage["original_columns_s"] if base else item["columns_s"]
            costs.append([stage["seconds"][method], projection])
            frame.extend(
                [stage["windows"][method], stage["original_window" if base else "shared_window"]]
            )
        tables[method] = np.asarray(costs)
        windows[method] = frame

    tables["disco"] = np.asarray(
        [[u["evolution_s"], u["projection_s"] + u["score_s"]] for u in reference[skip:]]
    )
    windows["disco"] = [(u["start"], u["end"]) for u in reference[skip:]]
    result = {}
    for name, data in tables.items():
        if data.shape != (4, 2) or not np.isfinite(data).all() or not (data > 0).all():
            raise ValueError("Expected four warm device measurements")
        stages = data.sum(axis=1)
        j = tables["disco"].sum(axis=1)
        result[name] = dict(
            raw_s=data.tolist(),
            evolution_s=float(data[:, 0].mean()),
            projection_score_s=float(data[:, 1].mean()),
            sum_s=float(stages.mean()),
            over_disco=float(stages.mean() / j.mean()),
            paired=ratio(stages, j),
            hardware=monitor(samples, windows[name]),
        )
    return result


def check(root: Path, live, report):
    """The reference gets a reionization midpoint and columns, not a free tau inverse."""
    folder = root / "disco"
    other = read(folder / "summary.json")
    if (
        any(
            other[k] != live[k]
            for k in (
                "device",
                "jax",
                "names",
                "input_sha256",
                "rounds",
                "batch",
                "scales",
                "components",
                "lens_reconstruction",
            )
        )
        or other.get("scope") != "native response only"
        or other["supplied"] != "ABCMB midpoint and four physical columns"
        or other["precision"] != "single"
        or other["split_derivatives"]
        or other["projection_batch"]["dual"] != 2
        or other["modes"] != 164
        or other["times"] != 600
        or other["packages"].get("disco-cmb") != "1.1.0"
        or other["packages"].get("disco-eb") != "2.7.0"
        or other["packages"]["modax-solvers"] != live["packages"]["modax-solvers"]
        or other["start"] <= live["end"]
        or len(other["calls"]["dual"]) != band.SIZE
        or other["pid"] == live["pid"]
    ):
        raise ValueError("Expected matched consecutive live ABCMB and conditional DISCO runs")
    device = telemetry(root / "gpu_samples.csv")
    span = device[(device[:, 0] >= live["start"]) & (device[:, 0] <= other["end"])]
    if len(span) < 2 or np.max(np.diff(span[:, 0])) > 30:
        raise ValueError("Missing continuous board telemetry")
    rows = [live["calls"][str(i)] for i in range(band.SIZE)]
    costs = timing(rows, other["calls"]["dual"], device)
    for arm in ("all", "passive", "shared", "lanes"):
        # Only charge the shared projection to the lane layout if the
        # device records prove that the same history was recovered.
        if arm == "lanes" and not report["lane_layout"]["exact"]:
            costs[arm] = dict(evolution_s=costs[arm]["evolution_s"], equivalent=False)
    a = band.inputs(root / "band-force", "dual")
    b = band.inputs(folder, "dual")
    return dict(
        times_s=costs,
        packages=other["packages"],
        supplied=other["supplied"],
        cold_s=other["calls"]["dual"][0]["total_s"],
        peak_reference=monitor(device, [(other["start"], other["end"])]),
        peak_live=monitor(device, [(live["start"], live["end"])]),
        evolution_profile=live["evolution_profile"]["name"],
        hardware_trace_gap_s=float(np.max(np.diff(span[:, 0]))),
        shared_to_disco=band.compare(a, b, np.asarray(live["scales"])),
    )
