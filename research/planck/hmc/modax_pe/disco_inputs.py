"""Export only the physical inputs needed for the matched conditional DISCO run."""

import argparse
import json
from pathlib import Path

import numpy as np

from .measure import digest


def export(folder, target, batches=6):
    meta = json.loads((folder / "summary.json").read_text())
    n = meta["completed"]
    if (
        meta["name"] != "double"
        or meta["batch"] != 8
        or len(meta["rounds"]) != 2 * n
        or not 6 <= batches <= min(n, len(meta["forwards"]) // 2)
    ):
        raise ValueError("Use the paired FP64 posterior archive with enough value calls")
    fields = ("rows", "z_reion", "dz_reion", "recorded")
    selected, rows = [], []
    for i in range(n):
        with np.load(folder / f"full_{i:03d}.npz", allow_pickle=False) as f:
            rows.append(f["rows"])
            if i < batches:
                selected.append({k: f[k] for k in fields})
    if meta["input_sha256"] != digest(np.stack(rows)):
        raise ValueError("Unmatched coordinates")
    with np.load(folder / "waves.npz", allow_pickle=False) as f:
        k = f["k"]
    if meta["wave_sha256"] != digest(k) or any(
        not np.all(np.isfinite(v)) for b in selected for v in b.values()
    ):
        raise ValueError("Invalid physical inputs")
    short = {k: meta[k] for k in ("name", "batch", "names", "components", "scales", "wave_sha256")}
    values = {
        key: value for key, value in meta["forwards"].items() if int(key.split("_")[-1]) < batches
    }
    if len(values) != batches * 2:
        raise ValueError("Missing corresponding value calls")
    short.update(
        completed=batches,
        forwards=values,
        rounds=meta["rounds"][: 2 * batches],
        input_sha256=digest(np.stack(rows[:batches])),
        parent_input_sha256=meta["input_sha256"],
    )
    target.mkdir(exist_ok=False, parents=True)
    np.savez(target / "waves.npz", k=k)
    for i, entry in enumerate(selected):
        np.savez(target / f"full_{i:03d}.npz", **entry)
    (target / "summary.json").write_text(json.dumps(short, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--batches", type=int, default=6)
    args = parser.parse_args()
    export(args.folder, args.target, args.batches)
