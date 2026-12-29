"""Separate physical work, algebra, scheduling and approximation changes in the end-to-end runs."""

import argparse
import json
from pathlib import Path

import numpy as np
from reference.cost import telemetry
from reference.paired_endpoints import contrast

from .compare_disco import costs, records
from .compare_forces import forces


def timing(stage):
    rows = stage["records"]
    series = (
        "host",
        "device",
        "transfer",
        "evolution",
        "projection",
        "score",
        "wait",
        "interval",
        "audit",
    )
    numbers = {s: np.array([r[s + "_s"] for r in rows]) for s in series}
    elapsed = stage["wall_s"]
    if elapsed < numbers["interval"].sum() - 1.0e-5 or np.min(numbers["wait"]) < 0:
        raise ArithmeticError("Inconsistent synchronized intervals")
    for a, b in zip(rows[:-1], rows[1:], strict=True):
        if b["host_begin"] < a["host_end"] or b["gpu_begin"] < a["gpu_end"]:
            raise ArithmeticError("Reordering inside a pipeline stage")
    overlap = sum(
        max(0.0, min(a["gpu_end"], b["host_end"]) - max(a["gpu_begin"], b["host_begin"]))
        for a, b in zip(rows[:-1], rows[1:], strict=True)
    )
    return dict(
        batches=len(rows),
        wall_s=elapsed,
        seconds_per_batch=elapsed / len(rows),
        rows_per_second=8 * len(rows) / elapsed,
        means={k: float(v.mean()) for k, v in numbers.items()},
        overlap_s=overlap,
        overlapped_fraction=float(overlap / sum(numbers["host"])),
        peak_MiB=max(r["peak_bytes"] for r in rows) / 2**20,
        fallback_phases=int(sum(sum(r["fallback"]) for r in rows)),
    )


def signals(ref, cand, scales, names):
    for key in ("rows", "recorded"):
        np.testing.assert_array_equal(ref[key], cand[key])
    delta = cand["c"] - ref["c"]
    ell = np.arange(2509)
    x = ref["rows"]

    def parts(a):
        return (a["parts"][:, :3] - a["recorded"]).reshape(-1, 4, 3)

    np.testing.assert_allclose(ref["parts"][:, 3], cand["parts"][:, 3], atol=1.0e-8, rtol=0)
    out = dict(
        max_abs_Dl_uK2=np.max(abs(delta) * ell * (ell + 1) / (2 * np.pi), axis=(0, 2)).tolist(),
        delta=contrast(x.reshape(-1, 4, 27), parts(ref), parts(cand), names),
    )
    if "stats" in ref:
        out["changed_mode_counters"] = int(np.any(ref["stats"] != cand["stats"], axis=-1).sum())
    if "grad" in ref:
        scatter = (x - x.mean(0)) / np.sqrt(len(x) - 1)
        out["smooth"] = forces(ref["grad"], cand["grad"], scales, scatter)
        out["guided"] = forces(
            ref["grad"] + ref["secant"], cand["grad"] + cand["secant"], scales, scatter
        )
    return out


def report(out, baseline, mode):
    folder = out / ("pipeline" + mode)
    d = json.loads((folder / "summary.json").read_text())
    trace = telemetry(out / "gpu_samples.csv")
    span = trace[(trace[:, 0] >= d["start"]) & (trace[:, 0] <= d["end"])]
    modes = [mode] if mode == "double" else ["single", "double"]
    dirs = {m: baseline / ("forces" + m) for m in modes}
    if (baseline / "disco/summary.json").exists():
        dirs["disco"] = baseline / "disco"
    controls = {m: json.loads((path / "summary.json").read_text()) for m, path in dirs.items()}
    for k in (
        "device",
        "jax",
        "batch",
        "names",
        "scales",
        "components",
        "lens_reconstruction",
        "wave_sha256",
        "atomic_rates",
    ):
        for m, b in controls.items():
            if m == "disco" and k in ("atomic_rates", "wave_sha256"):
                continue
            if b[k] != d[k]:
                raise ValueError("Different physical/solver convention " + k)
    if d["batch"] != 8 or d["lens_reconstruction"]:
        raise ValueError("Unexpected data selection")
    scales = np.asarray(d["scales"])
    total = len(d["rounds"]) // 2
    if total < 6 or total % 2:
        raise ValueError("Expected at least six pairs of rounds, with an even count")
    ans = dict(
        peak_board_MiB=float(span[:, 1].max()),
        telemetry_gap_s=float(np.max(np.diff(span[:, 0]))),
        wall_s=d["end"] - d["start"],
        stages={},
    )
    for label in ["value", "dual"]:
        log = d["calls"][label]
        if not log["identical"] or len(log["serial"]["records"]) != total:
            raise ValueError("Incomplete pipeline comparison")
        entry = ans["stages"][label] = {k: timing(log[k]) for k in ("first", "serial", "overlap")}
        entry["throughput_ratio"] = entry["serial"]["wall_s"] / entry["overlap"]["wall_s"]
        entry["comparisons"] = {}
        dual = label == "dual"
        keys = ["c", "parts", "recorded", "rows"] + (["grad", "secant"] if dual else [])
        cand = records(folder, [f"{label}_{i:03d}" for i in range(total)], keys + ["stats"])
        if np.any(cand["stats"][..., 0]) or not np.all(cand["stats"][..., 3] == 500):
            raise ArithmeticError("Incomplete physical evaluation")
        if not dual:
            value = cand
        else:
            delta = cand["parts"][:, :3] - value["parts"][:, :3]
            entry["max_primal_discrepancy"] = float(np.max(abs(delta.sum(1))))
            entry["primal_changed_simall"] = int(np.sum(abs(delta[:, 2]) > 1.0e-9))
        for m, b in controls.items():
            disco = m == "disco"
            for variant in ("disco",) if disco else ("full", "mixed", "linear"):
                if disco:
                    prefix = label
                    logs = b["calls"][label][:total]
                else:
                    fixed = variant == "linear"
                    prefix = (label + "_" if fixed else "" if dual else "value_") + variant
                    calls = b["factored" if fixed else "calls" if dual else "forwards"]
                    logs = [calls[f"{prefix}_{i:03d}"] for i in range(total)]
                ref = records(
                    dirs[m],
                    [f"{prefix}_{i:03d}" for i in range(total)],
                    keys + ([] if disco else ["stats"]),
                )
                key = m if disco else m + "_" + variant
                info = signals(ref, cand, scales, d["names"])
                means = costs(logs, 2)["timings"]
                info["baseline_s"] = {k: a["mean_s"] for k, a in means.items()}
                info["relative_time"] = {
                    k: entry[k]["seconds_per_batch"] / means["total"]["mean_s"]
                    for k in ("serial", "overlap")
                }
                if dual:
                    tag = "" if disco else variant + "_"

                    def columns(path, tag):
                        with (
                            np.load(path / f"columns_{tag}0.npz") as f,
                            np.load(path / f"columns_{tag}4.npz") as g,
                        ):
                            return np.concatenate((f["jac"], g["jac"]), axis=1)

                    a = columns(dirs[m], tag)
                    diff = columns(folder, "") - a
                    for kind, factor in (
                        ("C", 1.0),
                        ("D", np.arange(2509) * (np.arange(2509) + 1) / (2 * np.pi)),
                    ):

                        def norm(field):
                            return np.linalg.norm((field * factor).reshape(6, 8, -1), axis=-1)

                        info["max_relative_jacobian_" + kind] = float(np.max(norm(diff) / norm(a)))
                entry["comparisons"][key] = info
    return ans


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("baseline", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--modes", nargs="+", default=["double", "single"])
    a = p.parse_args()
    data = {m: report(a.run, a.baseline, m) for m in a.modes}
    a.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
