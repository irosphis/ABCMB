"""Compare shared linear stages and cyclic tangents at ten fixed Planck inputs."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

HMC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HMC / "stage"))
from analyze import collect, compare, metadata, telemetry, timings  # noqa: E402


def work():
    rows = [json.loads((HMC / name / "steps.json").read_text()) for name in ("moments", "shared")]
    np.testing.assert_array_equal(rows[0]["k"], rows[1]["k"])
    delta = np.array(rows[1]["steps"]) - np.array(rows[0]["steps"])
    return dict(attempts=[row["total_steps"] for row in rows],
                rejections=[row["rejected"] for row in rows],
                max_abs_change=int(abs(delta).max()), n_changed=int(np.count_nonzero(delta)))


def run(root):
    points = json.loads((HMC / "stage/points.json").read_text())
    samples = telemetry(root)
    expected = np.concatenate([np.array(points["seed_x"])] +
                              [np.array(m["positions"]).reshape(-1, 27) for m in points["moves"]])
    control = metadata(root / "cyclic")
    results = dict(cpu_steps=work())
    states = {}
    for name in ("cyclic", "shared"):
        cfg = metadata(root / name)
        for key in ("names", "scale", "center", "device", "jax", "blackjax", "L"):
            assert cfg[key] == points[key], key
        for key in ("seed", "dt", "cmb_modes", "transfer_modes"):
            assert cfg[key] == control[key], key
        assert cfg["chains"] == 2 and len(cfg["moves"]) == 1
        assert cfg["moves"][0]["label"] == "hmc" and cfg["implicit_jvp"] == name
        assert cfg["grid"] == "sparse" and cfg["modes"] == 200 and cfg["node_design"] is None
        assert cfg["saved_width"] == 25 and cfg["output_times"] == 500
        assert cfg["row_major"] and cfg["indexed_saves"] and cfg["compact_history"]
        assert cfg["linear_precision"] == "fp64" and cfg["host_background"]
        states[name] = collect(root, name, cfg, points)
        np.testing.assert_allclose(states[name]["x"], expected, rtol=0, atol=1e-12)
        t = timings(cfg, "matched", samples)
        assert len(t["batch_seconds"]) == 4 and t["hmc_recompile_s"] == 0
        t["pe_seconds"] = [e["seconds"] for e in cfg["events"] if e["phase"] == "matched_pe"]
        results[name] = dict(timings=t, decisions=cfg["moves"][0]["accept"],
                             probability=cfg["moves"][0]["prob"])
    results["comparison"] = compare(states["shared"], states["cyclic"], np.asarray(points["scale"]))
    logd = states["shared"]["parts"] - states["cyclic"]["parts"]
    results["lowE_changes"] = int(np.count_nonzero(logd[:, 2]))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.root), allow_nan=False, indent=2) + "\n")
