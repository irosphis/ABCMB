"""Attribute synchronized per-batch wall-time differences to disjoint measured intervals."""

import argparse
import json
from pathlib import Path

import numpy as np

STAGES = ("preparation", "evolution", "projection", "score", "other")


def vector(row, *, pipeline=False):
    """The visible cost of an overlapped producer is wait plus transfer, not host runtime."""
    if pipeline:
        total = row["interval_s"]
        inputs = row["wait_s"] + row["transfer_s"]
    else:
        total = row["total_s"]
        inputs = row.get("prepare_s", 0.0)
    score = row["score_s"]
    optics = row["finish_s"] - score if "finish_s" in row else row["projection_s"]
    stages = np.array((inputs, row["evolution_s"], optics, score))
    other = total - stages.sum()
    if np.any(stages < 0) or other < -1e-6 or not np.isfinite(total + other) or total <= 0:
        raise ArithmeticError("Invalid synchronized time partition")
    return np.append(stages, other)


def difference(a, b):
    """Differences are paired by positions. Retain signs and observed ranges."""
    if a.shape != b.shape or a.ndim != 2 or a.shape[1] != len(STAGES):
        raise ValueError("Timings must be aligned by batch")
    delta = a - b
    total = delta.sum(axis=1)
    costs = a.sum(axis=1)
    mean = float(total.mean())
    return dict(
        seconds=mean,
        batch_span=[float(total.min()), float(total.max())],
        faster_batches=int(np.sum(total > 0)),
        stage_seconds=dict(zip(STAGES, delta.mean(axis=0).tolist(), strict=True)),
        time_ratio=float(costs.mean() / b.sum(axis=1).mean()),
        stage_share_of_gap=(
            dict(zip(STAGES, (delta.mean(axis=0) / mean).tolist(), strict=True))
            if abs(mean) > 1.0e-12
            else None
        ),
    )


def batches(folder, key, tag, n):
    result = []
    for i in range(n):
        with np.load(folder / key / f"{tag}_{i:03d}.npz", allow_pickle=False) as f:
            result.append(f["rows"])
    pts = np.stack(result)
    if pts.shape != (n, 8, 27) or not np.isfinite(pts).all():
        raise ValueError("Need distinct matched physical batches")
    return pts


def analyze(baseline, candidate=None, *, n=6, skip=2, modes=("double", "single")):
    """Use the exact same ordered subset for each arm, including the reference."""
    if not 0 < skip < n:
        raise ValueError("Need cold and warm batches")
    ref = json.loads((baseline / "disco/summary.json").read_text())
    if ref["precision"] != "single" or ref["batch"] != 8 or ref["lens_reconstruction"]:
        raise ValueError("Unexpected reference model")

    def read(folder, key):
        log = json.loads((folder / key / "summary.json").read_text())
        for field in (
            "names",
            "scales",
            "components",
            "lens_reconstruction",
            "batch",
            "device",
            "jax",
        ):
            if log[field] != ref[field]:
                raise ValueError("Inconsistent " + field)
        if not log["atomic_rates"] or log["kernel"]["max_step"] != 0.03:
            raise ValueError("Mismatch in thermal or integration settings")
        return log

    out = dict(device=ref["device"], batches=n - skip, excluded=skip, width=8, modes={})
    for kind in ("value", "dual"):
        rows = batches(baseline, "disco", kind, n)
        if np.unique(rows[:, :, :6].reshape(-1, 6), axis=0).shape[0] != 8 * n:
            raise ValueError("Repeated physical inputs")
        times = {"disco": np.stack([vector(t) for t in ref["calls"][kind][skip:n]])}
        record = out["modes"][kind] = dict(cost={}, comparisons={})
        pairs = {}
        for mode in modes:
            original = "forces" + mode
            spec = read(baseline, original)
            variants = ["full", "mixed", "linear"]
            if mode == "double":
                variants.append("channels")
            for variant in variants:
                label = f"{mode}_{variant}"
                derived = variant in ("linear", "channels")
                prefix = (kind + "_" if derived else "value_" if kind == "value" else "") + variant
                feed = batches(baseline, original, prefix, n)
                np.testing.assert_array_equal(feed, rows)
                key = "factored" if derived else "forwards" if kind == "value" else "calls"
                seq = spec[key]
                times[label] = np.stack([vector(seq[f"{prefix}_{i:03d}"]) for i in range(skip, n)])
            pairs[mode + "_optics"] = (mode + "_full", mode + "_mixed")
            pairs[mode + "_algebra"] = (mode + "_mixed", mode + "_linear")
            if mode == "double":
                pairs["source_panels"] = ("double_mixed", "double_channels")
                pairs["lens_map"] = ("double_channels", "double_linear")
            if candidate is not None:
                folder = "pipeline" + mode
                tested = read(candidate, folder)
                np.testing.assert_array_equal(batches(candidate, folder, kind, n), rows)
                if (
                    not tested["calls"][kind]["identical"]
                    or tested["wave_sha256"] != spec["wave_sha256"]
                ):
                    raise ValueError("Expected identical serial and overlapped outputs")
                for arm in ("serial", "overlap"):
                    series = tested["calls"][kind][arm]["records"][skip:n]
                    times[mode + "_" + arm] = np.stack([vector(t, pipeline=True) for t in series])
                pairs[mode + "_execution"] = (mode + "_serial", mode + "_overlap")
                pairs[mode + "_shared_and_windows"] = (mode + "_linear", mode + "_serial")
        if "double" in modes and "single" in modes:
            for variant in ("full", "mixed", "linear"):
                pairs[variant + "_pe_precision"] = ("double_" + variant, "single_" + variant)
        for key, data in times.items():
            if data.shape != (n - skip, len(STAGES)):
                raise ValueError("Missing matched rows")
            costs = data.sum(axis=1)
            record["cost"][key] = dict(
                means_s=dict(zip(STAGES, data.mean(axis=0).tolist(), strict=True)),
                total_s=float(costs.mean()),
                span_s=[float(costs.min()), float(costs.max())],
                per_position_ms=float(costs.mean() * 125),
                speed_limit_if_zero_evolution=float(costs.mean() / (costs - data[:, 1]).mean()),
            )
            if key != "disco":
                pairs[key + "_vs_disco"] = (key, "disco")
        for label, (a, b) in pairs.items():
            record["comparisons"][label] = dict(first=a, second=b, **difference(times[a], times[b]))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("baseline", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--candidate", type=Path)
    p.add_argument("--modes", nargs="+", choices=("double", "single"), default=("double", "single"))
    a = p.parse_args()
    result = analyze(a.baseline, a.candidate, modes=a.modes)
    a.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for kind, d in result["modes"].items():
        for name, time in d["cost"].items():
            print(
                kind, name, round(time["total_s"], 4), np.round(list(time["means_s"].values()), 4)
            )
