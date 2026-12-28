"""Small synchronized benchmark helpers shared by two independent processes."""

import json
from pathlib import Path
import time

import jax
import numpy as np


def measured(f, *args):
    jax.block_until_ready(args)
    start = time.perf_counter()
    y = jax.block_until_ready(f(*args))
    return y, time.perf_counter() - start


def fixture():
    points = json.loads((Path(__file__).resolve().parents[1] / "stage/points.json").read_text())
    return np.array([points["seed_x"]] + [x for m in points["moves"] for x in m["positions"]])


def snapshot(folder, report):
    folder.mkdir(parents=True, exist_ok=True)
    tmp = folder / "summary.part"
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    tmp.replace(folder / "summary.json")


def save(folder, name, **values):
    tmp = folder / (name + ".part")
    with tmp.open("wb") as f:
        arrays = jax.device_get(values)
        if not all(np.isfinite(a).all() for a in arrays.values()):
            raise ValueError(f"Nonfinite output in {name}")
        np.savez(f, **arrays)
    tmp.replace(folder / (name + ".npz"))
