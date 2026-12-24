"""Evaluate the effects of changing sparse nodes on Plik and the six physical forces."""
import argparse
import json
from pathlib import Path
import sys

import jax
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "grid"))
from dynamics import coordinates
from force_split import gradient, split
from measure import collect, metadata
from score import make_force
from target import build_target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("previous", type=Path)
    parser.add_argument("--data", default=Path("data"), type=Path)
    parser.add_argument("--output", default=Path("sensitivity.json"), type=Path)
    parser.add_argument("--labels", nargs="+", default=["baseline", "nested", "shift"])
    args = parser.parse_args()
    assert jax.default_backend() == "cpu" and jax.config.x64_enabled
    spec = json.loads((Path(__file__).resolve().parents[2] / "nuisance.json").read_text())
    names, center, scale, score, _ = build_target(args.data, spec)
    encode, decode = coordinates(names, center, scale, spec)
    evaluate = make_force(score)
    ctrl = metadata(args.previous / "control")
    with np.load(args.previous / "control/metric.npz") as f:
        metric = f["root"]
    scores = {}
    for name in ("dense", *args.labels):
        directory = args.previous if name == "dense" else args.root
        cfg = metadata(directory / name)
        assert cfg["names"] == names == ctrl["names"]
        np.testing.assert_array_equal(scale, cfg["scale"])
        batch = collect(directory, name, cfg, ctrl)
        gc = gradient(batch, evaluate, scale)
        np.testing.assert_array_equal(gc[:, 3, :30], 0.)
        scores[name] = batch, gc
    x = scores["dense"][0]["x"]
    dx = np.asarray(decode(encode(x))[2])
    answer = {}
    for name in args.labels:
        row = split(name, "dense", scores, scale, dx, metric, evaluate)
        for key in ("delta_by_spectrum", "delta_by_band"):
            contributions = np.asarray(row["plik"][key])
            row["plik"]["rms_" + key] = np.sqrt(np.mean(contributions**2, axis=0)).tolist()
        answer[name] = row
        print(name, "mean Plik distance", np.mean(row["plik"]["distance"]),
              "RMS contributions", row["plik"]["rms_delta_by_band"])
    args.output.write_text(json.dumps(answer, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
