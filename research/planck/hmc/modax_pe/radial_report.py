"""Compare complete moving FP64 projection times on identical physical histories."""

import argparse
import json
from pathlib import Path
import numpy as np
from modax_pe.tail_work import summarize, RECIPROCALS, LAYOUTS
from modax_pe.regime_cost import order
from reference.cost import telemetry


def describe(base):
    run = base / "pipelinedouble"
    report = json.loads((run / "summary.json").read_text())
    times = telemetry(base / "gpu_samples.csv")
    raw = report["tail_work"]
    if (
        report["name"] != "double"
        or report["batch"] != 8
        or report["lens_reconstruction"]
        or report["components"] != ["Plik", "Commander", "SimAll", "prior"]
        or report["tail_input"]["wave_tiles"] != 4
    ):
        raise ValueError("Expected complete physical double histories")
    stats = summarize(run, report)
    labels = stats["labels"]
    if labels not in (RECIPROCALS, LAYOUTS):
        raise ValueError("Unexpected radial algorithms")
    n = 0
    for i, row in enumerate(raw["runs"]):
        for label in ("value", "dual"):
            if tuple(row[label]) != order(i, labels):
                raise ValueError("Unexpected launch order")
        reference = None
        for name in labels:
            pair = {}
            for label in ("value", "dual"):
                with np.load(run / f"tail_{label}_{name}_{i:03d}.npz", allow_pickle=False) as f:
                    if not all(np.isfinite(a).all() for a in f.values()):
                        raise ValueError("Nonfinite projection output")
                    pair[label] = dict(f)
                x = pair[label]["rows"]
                if reference is None:
                    reference = x
                np.testing.assert_array_equal(x, reference)
                n += len(x)
            m = stats["dual"][name]
            d = abs(pair["dual"]["parts"] - pair["value"]["parts"])
            m["max_dual_vs_value_score_difference"] = max(
                float(np.max(d)), m.get("max_dual_vs_value_score_difference", 0.0)
            )
    for label in ("value", "dual"):
        ref = stats[label]["packed"]["seconds"]
        for name in labels:
            data = stats[label][name]
            ratios = np.asarray(ref) / np.asarray(data["seconds"])
            data["paired_speedup_range"] = [float(ratios.min()), float(ratios.max())]
            data["faster_than_packed"] = int(np.count_nonzero(ratios > 1))
    span = times[(times[:, 0] >= raw["start"]) & (times[:, 0] <= raw["end"])]
    stats.update(
        peak_board_MiB=float(span[:, 1].max()),
        checked=n,
        device=report["device"],
        input_digest=report["input_sha256"],
        wave_digest=report["wave_sha256"],
        jax=report["jax"],
        versions=report["packages"],
        total_s=report["end"] - report["start"],
    )
    return stats


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    stats = describe(a.base)
    a.out.write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n")
    for k in ("value", "dual"):
        for n in stats["labels"]:
            m = stats[k][n]
            print(k, n, m["median_s"], m["speedup_vs_packed"], m["vs_packed"]["delta"]["max_abs"])
