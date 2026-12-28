"""Score the independent-trajectory T4 results in the CPU reference environment."""

import argparse
import json
from pathlib import Path

import numpy as np

from control import LIKES, check_model, config, get_model, score_supplied


def spectra(path):
    with np.load(path) as data:
        x, c, status = data["x"], data["c"], data["status"]
    if c.shape != (2, 4, 2509) or np.any(c[..., :2]) or not np.isfinite(c).all():
        raise ValueError(f"Invalid angular spectra in {path}")
    if status.shape != (2, 200, 4) or np.any(status[..., 0]) or np.any(status[..., 3] != 500):
        raise ValueError(f"Failed or incomplete solve in {path}")
    return x, c


def durations(program, key):
    result = {}
    for width, stats in program["widths"].items():
        if "trajectories_per_s" not in stats[key]:
            continue
        times = np.array(stats[key]["warm_s"])
        if times.shape != (4,) or not np.all(np.isfinite(times) & (times > 0)):
            raise ValueError(f"Incomplete timings for {key} at batch {width}")
        median = float(np.median(times))
        result[width] = dict(median=median, mean=times.mean(), spread=[min(times), max(times)],
                             us_per_mode=1.e6*median/(int(width)*200))
    return result


def evaluate(path, data):
    model = get_model(config(data))
    check_model(model)

    def score(points, skies):
        return np.array([score_supplied(model, x, c) for x, c in zip(points, skies, strict=True)])

    program = json.loads((path/"summary.json").read_text())
    x, ref = spectra(path/"thread_warp.npz")
    base = score(x, ref)
    ell = np.arange(ref.shape[-1])
    factor = ell*(ell+1)/(2*np.pi)
    report = dict(target=list(LIKES), baseline="warp", reference=base.tolist(),
                  program=program, methods={})
    for key in program["build"]:
        raw = program["widths"]["2"][key]
        if "failed_count" in raw or raw.get("nonfinite", False):
            print("Skipped failed solver", key)
            continue
        y, c = spectra(path/f"thread_{key}.npz")
        np.testing.assert_array_equal(x, y)
        direct = score(x, c)
        delta = direct-base
        # The symmetric displacement cancels the data residual for quadratic Plik.
        chi = 2*base[:, 0]-direct[:, 0]-score(x, 2*ref-c)[:, 0]
        if not np.all(chi > -1.e-9):
            raise ArithmeticError("Unexpected negative squared Plik distance")
        dist = np.sqrt(np.maximum(0., chi))
        times = durations(program, key)
        report["methods"][key] = dict(
            delta=delta.tolist(), total=delta.sum(axis=-1).tolist(), plik_distance=dist.tolist(),
            absolute_Dl=np.max(np.abs((ref-c)*factor), axis=-1).tolist(),
            rel_history=raw["largest_relative_norm"], durations=times)
        print(key, *[f'{k}:{v["median"]:.5f}' for k, v in times.items()],
              "delta", delta.sum(axis=-1), "D", dist, flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(args.path, args.data)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
