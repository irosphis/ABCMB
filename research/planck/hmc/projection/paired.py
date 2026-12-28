"""Compare native and cached interior forces in a matched two-chain experiment."""

import argparse
import json
from pathlib import Path

import numpy as np


def compare(root):
    folder = root / "paired"
    meta = json.loads((folder / "summary.json").read_text())
    assert meta["paired_interior"] and meta["endpoint_projection"] == "native"
    assert meta["interior_table"] == "float32" and meta["implicit_jvp"] == "shared"
    assert meta["host_background"] and meta["linear_precision"] == "fp64"
    assert meta["chains"] == 2 and meta["L"] == 2 and meta["grid"] == "sparse"
    assert meta["modes"] == 200 and meta["transfer_modes"] == 2496
    assert len(meta["moves"]) == 4 and meta["saved_width"] == 25
    assert [r["label"] for r in meta["moves"]] == ["native", "hmc", "hmc", "native"]
    result = {}
    events = meta["events"]
    for name in ["native", "hmc"]:
        moves = [r for r in meta["moves"] if r["label"] == name]
        clocks, stages, recompiles = [], [], []
        for move in moves:
            start = next(idx for idx, e in enumerate(events) if e["wall"] > move["wall"]) \
                if events[-1]["wall"] > move["wall"] else len(events)
            stages_here = events[start - 10:start]
            expected = ["interior" if name == "hmc" else "g", "g"]
            keys = ("bg", "pe", "cls", "score", "pullback")
            assert [e["phase"] for e in stages_here] == [t + "_" + k for t in expected for k in keys]
            stages.append({k: sum(e["seconds"] for e in stages_here[i::5]) for i, k in enumerate(keys)})
            clocks.append(move["seconds"])
            recompiles.append(sum(e["xla_s"] for e in stages_here))
        result[name] = dict(
            round_s=clocks, mean_round_s=float(np.mean(clocks)), stages_s=stages,
            mean_stages_s={key: float(np.mean([s[key] for s in stages])) for key in stages[0]},
            xla_events_in_stages_s=recompiles,
            probability=[m["prob"] for m in moves], accepted=[m["accept"] for m in moves],
        )
    result["ratio"] = result["native"]["mean_round_s"] / result["hmc"]["mean_round_s"]
    for i in range(2):
        with np.load(folder / f"native_{i}.npz") as a, np.load(folder / f"hmc_{i}.npz") as b:
            for k in ("p0", "key", "keys"):
                np.testing.assert_array_equal(a[k], b[k])
            if i == 0:
                np.testing.assert_array_equal(a["x_step0"], b["x_step0"])
                d = b["parts_step0"] - a["parts_step0"]
                result["first_interior_delta_log_likelihood"] = d[:, :3].sum(-1).tolist()
    result["setup_s"] = {e["phase"]: e["seconds"] for e in events if e["phase"].startswith("radial")}
    result["table_MiB"] = meta["radial_table_MiB"]
    result["peak_MiB"] = max(e["peak_bytes"] for e in events) / 2**20
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(compare(args.root), indent=2, allow_nan=False) + "\n")
