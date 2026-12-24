"""Extract or restore the ten physical inputs of the previous T4 experiment."""
import argparse
import json
from pathlib import Path

import numpy as np


def extract(folder, output):
    meta = json.loads((folder / "summary.json").read_text())
    fields = ("names", "scale", "center", "device", "jax", "blackjax", "L")
    data = {k: meta[k] for k in fields}
    with np.load(folder / "seed.npz") as z:
        data["seed_x"] = z["x"].tolist()
    assert meta["L"] == 2 and len(meta["moves"]) == 2
    data["moves"] = []
    for i, move in enumerate(meta["moves"]):
        assert move["i"] == i and move["label"] == "hmc"
        with np.load(folder / f"hmc_{i}.npz") as z:
            points = [z[f"x_step{j}"].tolist() for j in range(meta["L"])]
        data["moves"].append({"label": "hmc", "i": i, "positions": points})
    output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def restore(source, folder):
    data = json.loads(source.read_text())
    folder.mkdir(parents=True, exist_ok=False)
    x = np.asarray(data.pop("seed_x"))
    assert x.shape == (2, 27) and np.isfinite(x).all()
    np.savez(folder / "seed.npz", x=x)
    for move in data["moves"]:
        pts = np.asarray(move.pop("positions"))
        assert pts.shape == (data["L"], *x.shape) and np.isfinite(pts).all()
        np.savez(folder / f"hmc_{move['i']}.npz", **{f"x_step{i}": v for i, v in enumerate(pts)})
    (folder / "summary.json").write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--extract", action="store_true")
    p.add_argument("--json", type=Path, default=Path(__file__).with_name("points.json"))
    args = p.parse_args()
    if args.extract:
        extract(args.folder, args.json)
    else:
        restore(args.json, args.folder)
