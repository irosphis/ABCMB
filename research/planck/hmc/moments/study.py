"""Rebuild the matched Planck history comparison from two raw output directories."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stage"))
from analyze import collect, compare, metadata, telemetry, timings  # noqa: E402


def run(root):
    points = json.loads((Path(__file__).resolve().parents[1] / "stage/points.json").read_text())
    expected = np.concatenate([np.array(points["seed_x"])] +
                              [np.array(m["positions"]).reshape(-1, 27) for m in points["moves"]])
    samples = telemetry(root)
    result, data = {}, {}
    for name in ("full", "compact"):
        cfg = metadata(root / name)
        for key in ("names", "scale", "center", "device", "jax", "blackjax", "L"):
            assert cfg[key] == points[key], key
        assert cfg["grid"] == "sparse" and cfg["modes"] == 200 and cfg["transfer_modes"] == 2496
        assert cfg["chains"] == 2 and cfg["implicit_jvp"] == "cyclic"
        assert cfg["row_major"] and cfg["indexed_saves"] and cfg["node_design"] is None
        assert cfg["compact_history"] == (name == "compact")
        assert cfg.get("linear_precision", "fp64") == "fp64"
        assert cfg["state_width"] == 103 and cfg["output_times"] == 500
        assert cfg["saved_width"] == (25 if name == "compact" else 103)
        assert len(cfg["moves"]) == 1 and cfg["moves"][0]["label"] == "hmc"
        if name == "full":
            ref = cfg
        for key in ("dt", "seed", "cmb_modes"):
            assert cfg[key] == ref[key]
        data[name] = collect(root, name, cfg, points)
        np.testing.assert_allclose(data[name]["x"], expected, atol=1e-12, rtol=0)
        stats = timings(cfg, "matched", samples)
        assert len(stats["batch_seconds"]) == 4 and not stats["hmc_recompile_s"]
        stats["pe_seconds"] = [e["seconds"] for e in cfg["events"] if e["phase"] == "matched_pe"]
        peak = next(e["peak_bytes"] for e in cfg["events"] if e["phase"] == "init_g_pe")
        stats["peak_through_first_pe_MiB"] = peak / 2**20
        # One primal and four active tangents per slab. This counts the logical
        # save arrays only. JAX may fuse, alias or duplicate physical buffers.
        stats["history_per_slab_MiB"] = 2 * 100 * 5 * 500 * cfg["saved_width"] * 8 / 2**20
        result[name] = dict(timings=stats, accepted=cfg["moves"][0]["accept"],
                            probabilities=cfg["moves"][0]["prob"])
    residuals = compare(data["compact"], data["full"], np.asarray(points["scale"]))
    residuals["max_abs"] = {k: float(np.max(np.abs(v - data["full"][k])))
                            for k, v in data["compact"].items()}
    with np.load(root / "full/hmc_0.npz") as a, np.load(root / "compact/hmc_0.npz") as b:
        assert set(a.files) == set(b.files)
        residuals["hmc_unequal_arrays"] = [k for k in a.files if not np.array_equal(a[k], b[k])]
    result["comparison"] = residuals
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    options.output.write_text(json.dumps(run(options.root), allow_nan=False, indent=2) + "\n")
