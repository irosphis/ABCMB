"""Time cross-checkpoint thermal previews and compare a complete saved trajectory prefix."""

import argparse
import json
from pathlib import Path

import numpy as np

from .chain_groups import production_work
from .table_lifetime import compare_arrays


def costs(summary):
    """Use end-to-end block intervals as well as device-synchronized scan times."""
    blocks = summary["series"]
    if (
        summary.get("pipeline_blocks") != "measure"
        or len(blocks) < 8
        or len(blocks) % 4
        or len(blocks) != summary["blocks"]
        or any(s["new_worker"] for s in blocks[1:])
    ):
        raise ValueError("Use uninterrupted, complete ABBA quartets")
    work = production_work(summary)
    if work["inherited_blocks"] != len(blocks) // 2:
        raise ValueError("Incorrect number of previews")
    samples = []
    # Drop the first complete quartet to keep the order balanced.
    for prev, row in zip(blocks[3:-1], blocks[4:], strict=True):
        interval = row["end"] - prev["end"]
        if interval <= 0 or prev["end"] > row["start"]:
            raise ValueError("Non-monotonic checkpoint intervals")
        (producer,) = row["host"]
        samples.append(
            dict(
                preview=prev["send_next"],
                scan_s=row["first_s"],
                interval_s=interval,
                checkpoint_s=row["start"] - prev["end"],
                visible_s=producer["visible_s"],
                queued_wait_s=producer["queued_wait_s"],
                producer_s=producer["producer_s"],
            )
        )
    if [s["preview"] for s in samples] != [False, True, True, False] * (len(samples) // 4):
        raise ValueError("Missing ABBA boundary")
    by_metric = {}
    for k in samples[0]:
        if k == "preview":
            continue
        x = np.asarray([s[k] for s in samples]).reshape(-1, 4)
        normal = x[:, (0, 3)].mean(axis=1)
        overlap = x[:, (1, 2)].mean(axis=1)
        savings = normal - overlap
        by_metric[k] = dict(
            normal=float(normal.mean()),
            overlap=float(overlap.mean()),
            mean_saved=float(savings.mean()),
            quartets_saved=savings.tolist(),
            wins=int((savings > 0).sum()),
        )
    return dict(
        work=work,
        dropped_blocks=4,
        measured_blocks=len(samples),
        per_block=by_metric,
        samples=samples,
    )


def compare(control, treatment):
    a, b = (json.loads((p / "summary.json").read_text()) for p in (control, treatment))
    n = b["blocks"]
    if (
        n > a["blocks"]
        or a.get("pipeline_blocks")
        or any(r["completed"] != r["blocks"] * r["block"] for r in (a, b))
    ):
        raise ValueError("Require a completed no-preview control of at least the tested length")
    for field in (
        "device",
        "jax",
        "names",
        "kernel",
        "steps",
        "dt",
        "seed",
        "block",
        "chains",
        "pilot",
        "pilot_response_sha256",
        "metric_sha256",
        "origin_sha256",
        "components",
        "endpoint_lowE",
        "lens_reconstruction",
        "lowE_force",
        "target_options",
        "endpoint_sky",
        "pipeline_rounds",
        "host_workers",
        "primary_spline",
        "phase_precision",
        "foreground",
        "multiple_try",
        "value_groups",
        "value_group_size",
    ):
        if a[field] != b[field]:
            raise ValueError(f"Unmatched input at {field}")
    if a["pilot_bank"]["sha256"] != b["pilot_bank"]["sha256"]:
        raise ValueError("Pilot bank changed")
    if a.get("endpoint_thermal") != b.get("endpoint_thermal"):
        raise ValueError("Thermal model changed")
    for field in ("schedule", "method", "reference_sha256", "primary_matrix_sha256", "storage"):
        if a["common_grid"][field] != b["common_grid"][field]:
            raise ValueError(f"Grid changed at {field}")
    names = ["initial.npz", "metric.npz", "primary-spline.npz"]
    names.extend(f"{kind}_{i:04d}.npz" for i in range(n) for kind in ("block", "carry", "sky"))
    return dict(
        device=b["device"],
        jax=b["jax"],
        chains=b["chains"],
        rounds=b["completed"],
        rounds_per_block=b["block"],
        reverse=b["reverse"],
        prefix=compare_arrays(control, treatment, names),
        timing=costs(b),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("control", type=Path)
    p.add_argument("treatment", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    report = compare(args.control, args.treatment)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
