"""Compare full and streamed construction at an identical FP64-ODE HMC prefix."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from reference.cost import telemetry


def footprint(report, trace, blocks):
    """Separate the live table bound, allocator high water mark and sampled board usage."""
    grid = report["common_grid"]
    master = grid["master_table_bytes"]
    table = grid["table_bytes"]
    sizes = [(hi - lo) * nl for lo, hi, _, _, nl in grid["tiles"]]
    if (
        grid["storage"] != "float32"
        or 2 * table != master
        or not sizes
        or min(sizes) < 1
        or master % (sum(sizes) * grid["schedule"]["radials"] * 8)
    ):
        raise ValueError("Inconsistent radial table sizes")
    largest = max(sizes) * (master // sum(sizes))
    build = grid.get("build_storage", "full master")
    if build not in ("full master", "cast per tile"):
        raise ValueError("Unexpected storage policy")
    if build == "cast per tile" and grid.get("largest_master_tile_bytes") != largest:
        raise ValueError("The largest FP64 tile disagrees with the layout")
    series = report["series"][:blocks]
    if blocks < 2 or len(series) != blocks:
        raise ValueError("Need two or more complete blocks")
    start, end = report["start"], series[-1]["end"]
    samples = trace[(trace[:, 0] >= start) & (trace[:, 0] <= end)]
    if len(samples) < 2 or np.any(np.diff(samples[:, 0]) <= 0):
        raise ValueError("Expected time-ordered samples in the common window")
    gap = np.diff(np.r_[start, samples[:, 0], end]).max()
    if gap > 5:
        raise ValueError("Missing GPU telemetry in the common window")
    return dict(
        build=build,
        table_bytes=table,
        master_bytes=master,
        largest_master_tile_bytes=largest,
        live_table_bound_bytes=table + (master if build == "full master" else largest),
        setup_s=grid["setup_s"],
        max_sample_gap_s=float(gap),
        board_peak_MiB=float(samples[:, 1].max()),
        allocator_peak_MiB=max(row["peak_bytes"] for row in series) / 2**20,
        allocator_last_MiB=series[-1]["live_bytes"] / 2**20,
        median_round_s=float(np.median([row["first_s"] for row in series[1:]])) / report["block"],
    )


def compare_arrays(base, streamed, files):
    """Include all state, proposal, force, foreground and saved-sky arrays."""
    count = different = changed = 0
    max_abs = {}
    inputs = [hashlib.sha256(), hashlib.sha256()]
    for name in files:
        with (
            np.load(base / name, allow_pickle=False) as a,
            np.load(streamed / name, allow_pickle=False) as b,
        ):
            if set(a.files) != set(b.files) or not a.files:
                raise ValueError(f"Array set mismatch in {name}")
            for key in sorted(a.files):
                x, y = a[key], b[key]
                if x.shape != y.shape or x.dtype != y.dtype or x.dtype.kind not in "biuf":
                    raise ValueError(f"Array layout mismatch in {name} at {key}")
                count += 1
                for digest, value in zip(inputs, (x, y), strict=True):
                    digest.update(f"{name} {key} {value.shape} {value.dtype.str}\n".encode())
                    digest.update(value.tobytes())
                if x.tobytes() == y.tobytes():
                    continue
                different += 1
                if key in ("accepted", "fg_accept"):
                    changed += np.count_nonzero(x != y)
                if x.dtype.kind == "f":
                    if not (np.isfinite(x).all() and np.isfinite(y).all()):
                        raise ValueError("Nonfinite array differences")
                    max_abs[key] = max(max_abs.get(key, 0.0), float(np.max(np.abs(x - y))))
                elif key not in ("accepted", "fg_accept"):
                    raise ValueError(f"Changed auxiliary flag or random input in {name} at {key}")
    return dict(
        arrays=count,
        different=different,
        changed_decisions=int(changed),
        max_abs=max_abs,
        sha256=[h.hexdigest() for h in inputs],
    )


def compare(before, after):
    """Supply the two out/stream folders, each with its sibling gpu_samples.csv."""
    pair = [before, after]
    a, b = reports = [json.loads((p / "summary.json").read_text()) for p in pair]
    for key in (
        "device",
        "jax",
        "seed",
        "pilot",
        "kernel",
        "ode_precision",
        "target_options",
        "endpoint",
        "endpoint_sky",
        "metric_sha256",
        "origin_sha256",
        "pilot_response_sha256",
        "chains",
        "block",
        "steps",
        "dt",
        "pipeline_rounds",
        "foreground",
        "lowE_force",
        "endpoint_lowE",
        "components",
        "lens_reconstruction",
        "names",
        "value_group_size",
        "value_groups",
    ):
        if a[key] != b[key]:
            raise ValueError(f"Control changed at {key}")
    if a["pilot_bank"]["sha256"] != b["pilot_bank"]["sha256"]:
        raise ValueError("Pilot changed")
    for key in (
        "reference_sha256",
        "schedule",
        "method",
        "tiles",
        "lens_width",
        "long_count",
        "fiducial",
    ):
        if a["common_grid"][key] != b["common_grid"][key]:
            raise ValueError(f"Grid changed at {key}")
    if a["ode_precision"] != "double" or any(
        r.get("phase_precision") or r.get("multiple_try") for r in reports
    ):
        raise ValueError("Expected full FP64 evolution and the original foreground move")
    n = b["blocks"]
    if n > a["blocks"] or any(r["completed"] != r["block"] * r["blocks"] for r in reports):
        raise ValueError("Expected completed HMC runs with matched prefixes")
    cost = [
        footprint(r, telemetry(p.parent / "gpu_samples.csv"), n)
        for p, r in zip(pair, reports, strict=True)
    ]
    if [m["build"] for m in cost] != ["full master", "cast per tile"]:
        raise ValueError("Need the full constructor followed by the streamed constructor")
    names = ["metric.npz", "initial.npz"]
    names.extend(f"{k}_{i:04d}.npz" for i in range(n) for k in ("block", "sky", "carry"))
    return dict(
        device=b["device"],
        jax=b["jax"],
        rounds=n * b["block"],
        chains=b["chains"],
        reference_sha256=b["common_grid"]["reference_sha256"],
        full=cost[0],
        streamed=cost[1],
        prefix=compare_arrays(*pair, names),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("full", type=Path)
    p.add_argument("streamed", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    result = compare(args.full, args.streamed)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
