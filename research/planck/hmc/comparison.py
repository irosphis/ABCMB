"""Compare conditional chains after removing warmup, accounting for concurrent CPU work."""

import json
from pathlib import Path

import numpy as np
from diagnostics import summarize

if __name__ == "__main__":
    paths = ["conditional/rw.npz", "isolated/rw.npz", "conditional/hmc.npz"]
    with np.load(paths[0]) as x, np.load(paths[1]) as y:
        np.testing.assert_array_equal(x["accepted"], y["accepted"])
        np.testing.assert_allclose(x["x"], y["x"], rtol=1e-10, atol=1e-10)
    rw, hmc = [summarize(p) for p in paths[1:]]
    assert rw["names"] == hmc["names"] and rw["total_per_chain"] == hmc["total_per_chain"] == 4096
    scale = np.sqrt((np.array(rw["std"]) ** 2 + np.array(hmc["std"]) ** 2) / 2)
    means = abs(np.array(rw["mean"]) - np.array(hmc["mean"])) / scale
    print("ESS/s", rw["median_ess_per_s"], hmc["median_ess_per_s"])
    result = dict(
        rw=rw,
        hmc=hmc,
        ratio=hmc["median_ess_per_s"] / rw["median_ess_per_s"],
        max_mean_shift_pooled_sd=float(means.max()),
        worst_name=rw["names"][means.argmax()],
    )
    print("max standardized mean difference", means.max(), result["worst_name"])
    Path("conditioned.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
