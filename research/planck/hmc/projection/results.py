"""Summarize cached projection costs without mixing setup and warm calls."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from assess import assess, load


def analyze(root):
    folder = root / "projection"
    meta = json.loads((folder / "summary.json").read_text())
    assert meta["device"] == "Tesla T4" and meta["jax"] == "0.8.1"
    assert meta["repeats"] == 4 and not meta["stream"] and meta["block"] == 32
    assert meta.get("low", 0) == 0 and not meta.get("taper", False)
    readings = meta["events"]

    def stats(name):
        warm = np.array([readings[f"{name}_warm_{i}"] for i in range(meta["repeats"])])
        assert np.all(warm > 0)
        return dict(first_s=readings[name + "_first"], mean_s=float(warm.mean()),
                    warm_s=warm.tolist())

    with (root / "gpu_samples.csv").open() as f:
        high = max(int(row[1].split()[0]) for row in list(csv.reader(f))[1:])
    rows = {}
    native = folder / "native.npz"
    modes = ["native", "float32"]
    failure = None
    if (folder / "float64.npz").exists():
        modes.append("float64")
    else:
        log = (root.parent / "runtime/run.log").read_text()
        if "RESOURCE_EXHAUSTED: Out of memory" not in log or "float64_build" in readings:
            raise ValueError("Unexplained missing FP64 result")
        failure = "FP64 table construction ran out of GPU memory"
    for name in modes:
        data = load(folder / f"{name}.npz")
        with np.load(folder / f"{name}_forward.npz") as f:
            np.testing.assert_array_equal(f["x"], data["x"])
            delta = float(abs(f["c"] - data["c"]).max())
        rows[name] = dict(build_s=readings.get(name + "_build", 0.),
                          table_MiB=meta.get(name + "_table_MiB", 0.),
                          max_forward_jvp_difference_uK2=delta,
                          forward=stats(name + "_forward"), jac=stats(name + "_jac"))
        for mode in ("forward", "jac"):
            row = rows[name][mode]
            row["ratio"] = rows["native"][mode]["mean_s"] / row["mean_s"]
    candidates = [folder / f"{name}.npz" for name in modes[1:]]
    result = assess(native, candidates)
    if failure is None:
        assert result.keys() == json.loads((root / "assess.json").read_text()).keys()
    return dict(failure=failure, benchmark=rows, split_float32=dict(unlensed=stats("unlensed"), lens=stats("lens")),
                max_abs_split_uK2=meta["max_abs_split_uK2"],
                jax_peak_MiB=max(meta["peak_MiB"].values()), sampled_peak_MiB=high,
                numerical=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(analyze(args.root), indent=2, allow_nan=False) + "\n")
