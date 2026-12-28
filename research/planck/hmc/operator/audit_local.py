"""Compute paired timings and final-state diagnostics from the local CUDA experiment."""

import argparse
import json
from pathlib import Path

import numpy as np


def audit(folder):
    report = json.loads((folder / "summary.json").read_text())
    raw = report["cuda"]["warm_s"]
    times = {k: np.array(v) for k, v in raw.items()}
    local = times["local_pipeline"]
    assert all(x.shape == local.shape and np.all(np.isfinite(x) & (x > 0)) for x in times.values())
    result = {"pairs": len(local), "timing_ms": {}, "ratio_to_local_pipeline": {}}
    for name, x in times.items():
        result["timing_ms"][name] = (np.quantile(x, [0., .5, 1.])*1e3).tolist()
        if name in ("native", "pipeline"):
            result["ratio_to_local_pipeline"][name] = dict(
                faster_count=int(np.sum(local < x)), median=float(np.median(x / local)),
                min=float(np.min(x / local)), max=float(np.max(x / local)))
    with np.load(folder / "last.npz", allow_pickle=False) as saved:
        ref, test = saved["native"], saved["local"]
        n = report["modes"]*report["cosmologies"]
        assert ref.shape == test.shape == (n, 9, 103)
        assert np.all(np.isfinite(ref)) and np.all(np.isfinite(test))
        # Omit eta, the first metric component. It can dominate the initial norm.
        norm = np.max(abs(ref[:, 0, 1:]), axis=1)
        assert np.all(norm > 0.)
        diff = np.max(abs(test[:, 0, 1:] - ref[:, 0, 1:]), axis=1)
        result["final_nonmetric_max_relative"] = float(np.max(diff/norm))
        # The smallest absolute tolerance over the three k ranges is 1e-10.
        # Dropping the positive relative term gives an upper bound on the
        # normalized RMS of the final estimate, regardless of the k tier.
        result["final_normalized_estimate_bound"] = {
            name: float(np.max(np.sqrt(np.mean((x[:, 1]/1e-10)**2, axis=1))))
            for name, x in (("native", ref), ("local", test))}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(json.dumps(audit(parser.parse_args().folder), indent=2, allow_nan=False))
