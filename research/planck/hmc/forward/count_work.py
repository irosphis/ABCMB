"""Compare accepted plus rejected Rodas trials from two independent CUDA implementations."""

import argparse
import json
from pathlib import Path

import numpy as np


def distribution(waves, attempts, rejected):
    if attempts.shape != (len(waves), 2) or rejected.shape != attempts.shape:
        raise ValueError("Expected two trajectories per wave mode")
    if not np.all((attempts > rejected) & (rejected >= 0)) or not np.all(np.diff(waves) > 0):
        raise ArithmeticError("Invalid trial count or wave grid")
    bins = {}
    for name, lo, hi in [("all", 0., np.inf), ("small", 0., .01), ("acoustic", .01, .5),
                         ("tail", .5, np.inf)]:
        use = (waves > lo) & (waves <= hi)
        x = attempts[use]
        if not x.size:
            continue
        bins[name] = dict(waves=len(x), trials=int(x.sum()), rejected=int(rejected[use].sum()),
                          per_trajectory=float(x.mean()), percentiles=np.percentile(
                              x, [0, 25, 50, 75, 90, 95, 100]).tolist())
    return bins


def compare(abcmb, disco):
    ra = json.loads((abcmb/"summary.json").read_text())
    rb = json.loads((disco/"summary.json").read_text())
    if ra["gpu"] != rb["device"]:
        raise ValueError("Expected a matched device")
    with np.load(disco/"abcmb_waves.npz") as f:
        waves = f["k"]
        rows = f["rows"]
    results = dict(device=ra["gpu"], implementations={}, comparisons={})
    trials = {}
    for name, info in rb["studies"].items():
        with np.load(disco/f"{name}.npz") as f:
            np.testing.assert_array_equal(f["rows"], rows)
            k = f["k"]
            rejected = f["rejected_steps"].reshape(len(k), 2).astype(np.int64)
            accepted = f["accepted_steps"].reshape(len(k), 2).astype(np.int64)
            loop = f["loop_steps"].reshape(len(k), 2).astype(np.int64)
            attempted = accepted+rejected
            if np.any(loop >= info["max_steps"]) or np.any(attempted >= info["max_steps"]):
                raise ArithmeticError(f"Solver reached trial budget in {name}")
            if name == "abcmb_waves":
                trials["disco"] = attempted
            result = dict(seconds=info["median_s"], work=distribution(k, attempted, rejected),
                          loop_sum=int(loop.sum()), loop_minus_trials=int((loop-attempted).sum()),
                          output_times=info["n_save"])
            results["implementations"]["disco_"+name] = result

    for group, key in [("scalar", "control"), ("primal", "fast-base")]:
        info = ra["cases"][group][key]
        if not info["ok"] or info["failures"] != 0:
            raise ArithmeticError(f"Invalid history in {key}")
        with np.load(abcmb/f"{group}-{key}.npz") as f:
            status = f["stats"]
        if np.any(status[..., 0]) or np.any(status[..., 3] != 500):
            raise ArithmeticError("Incomplete ABCMB history")
        attempted = status[..., 1].T.astype(np.int64)
        rejected = status[..., 2].T.astype(np.int64)
        if attempted.sum() != info["steps"] or rejected.sum() != info["rejected"]:
            raise ValueError("Trial counters disagree with the launch log")
        trials[key] = attempted
        results["implementations"]["abcmb_"+key] = dict(
            seconds=info["med_s"], work=distribution(waves, attempted, rejected), output_times=500)
    for value in results["implementations"].values():
        value["batch_seconds_per_million_attempts"] = value["seconds"]*1.e6/value["work"]["all"]["trials"]

    methods = results["implementations"]
    for key in ("control", "fast-base"):
        a = methods["abcmb_"+key]
        b = methods["disco_abcmb_waves"]
        count_ratio = trials[key].sum()/trials["disco"].sum()
        speed_ratio = a["seconds"]/b["seconds"]
        results["comparisons"][key] = dict(
            total_ratio=speed_ratio, trials_ratio=count_ratio, residual_ratio=speed_ratio/count_ratio,
            time_over_reference=a["seconds"]/methods["disco_reference"]["seconds"],
            wave_ratio_percentiles=np.percentile(
                trials[key]/trials["disco"], [0, 25, 50, 75, 90, 95, 100]).tolist())
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("abcmb", type=Path)
    parser.add_argument("disco", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = compare(args.abcmb, args.disco)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(report["comparisons"])
