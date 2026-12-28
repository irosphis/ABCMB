"""Estimate shifts between two replays and CLASS on one retained Markov sample."""

import argparse
import json
from pathlib import Path

import numpy as np

from diagnostics import ess


def weights(logw):
    p = np.exp(logw - logw.max())
    return p / p.mean()


def contrast(x, source, destination, names):
    """The original sample represents the recorded chain, even after a replay."""
    if not (np.isfinite(x).all() and np.isfinite(source).all() and np.isfinite(destination).all()):
        raise ArithmeticError("Nonfinite matched points")
    if x.shape[:2] != source.shape[:2] or destination.shape != source.shape:
        raise ValueError("Input axes must agree")
    n, chains, _ = x.shape
    if n % 4 or n < 12 or chains < 2:
        raise ValueError("Need at least two chains of 12 or more points, divisible by four")
    a = weights(source.sum(-1))
    b = weights(destination.sum(-1))
    diff = destination - source
    total = diff.sum(-1)
    report = {
        "mean_loglike": float(total.mean()),
        "centered_rms": float(total.std()),
        "max_abs": float(abs(total).max()),
        "component_sd": diff.std(axis=(0, 1)).tolist(),
        "changed_simall": int((abs(diff[..., 2]) > 1.0e-9).sum()),
        "source_kish_fraction": float(1.0 / (a * a).mean()),
        "destination_kish_fraction": float(1.0 / (b * b).mean()),
        "parameters": {},
    }
    for i, name in enumerate(names):
        v = x[:, :, i]
        sd = v.std(ddof=1)
        if not sd > 0.0:
            raise ValueError(f"No variation in {name}")
        u, w = (a * v).mean(), (b * v).mean()
        influence = b * (v - w) - a * (v - u)
        effective = (
            ess(influence.T.reshape(2 * chains, -1)) if np.ptp(influence) else influence.size
        )
        mcse = influence.std(ddof=1) / np.sqrt(effective)
        report["parameters"][name] = {
            "source_mean": float(u),
            "destination_mean": float(w),
            "sd": float(sd),
            "shift_in_sd": float((w - u) / sd),
            "mcse_in_sd": float(mcse / sd),
            "influence_ess": float(effective),
        }
    return report


def paired(folder, replay):
    cfg = json.loads((folder / "config.json").read_text())
    meta = json.loads((replay / "summary.json").read_text())
    if meta["parameters"] != cfg["names"]:
        raise ValueError("The replays have different parameter orders")
    paths = sorted(folder.glob("row_*.npz"))
    if not len(meta["batches"]) == len(paths) == len(list(replay.glob("row_*.npz"))):
        raise ValueError("Incomplete paired sample")
    samples, offsets = [], []
    for i, path in enumerate(paths):
        step = int(path.stem.split("_")[1])
        if step != cfg["first"] + i * cfg["stride"] or step != meta["batches"][i]["round"]:
            raise ValueError(f"Mismatched round {step}")
        with np.load(path) as a, np.load(replay / path.name) as b:
            np.testing.assert_array_equal(a["x"], b["x"])
            samples.append(a["x"])
            base = a["abcmb"]
            channels = np.stack((base, b["parts"], b["new_parts"], a["cobaya"]))
            offsets.append(channels - base)
    x = np.stack(samples)
    shifts = np.stack(offsets, axis=0).transpose(1, 0, 2, 3)
    for a in shifts[..., 3]:
        np.testing.assert_allclose(a, a[0, 0], rtol=0.0, atol=1.0e-9)
    methods = dict(zip(["stored", "native", "optimized", "CLASS"], shifts[..., :3], strict=True))
    results = {
        "device": meta["device"],
        "setup_s": meta["setup_s"],
        "peak_MiB": meta["peak_MiB"],
        "steps": len(x),
        "chains": x.shape[1],
        "distinct": len(np.unique(x.reshape(-1, x.shape[-1]), axis=0)),
        "common_warmup_pairs": 2,
        "stages": ["background", "perturbations", "projection"],
        "components": cfg["components"],
        "timings": {},
        "contrasts": {},
    }
    for key in ("native", "optimized"):
        batch = [item[key] for item in meta["batches"][2:]]
        t = np.array([r["total_s"] for r in batch])
        results["timings"][key] = {
            "mean_s": float(t.mean()),
            "median_s": float(np.median(t)),
            "sd_s": float(t.std(ddof=1)),
            "mean_stages_s": np.mean([r["stages_s"] for r in batch], axis=0).tolist(),
        }
    for left, right in [
        ("stored", "native"),
        ("native", "optimized"),
        ("stored", "CLASS"),
        ("native", "CLASS"),
        ("optimized", "CLASS"),
    ]:
        key = f"{left}_to_{right}"
        results["contrasts"][key] = contrast(x, methods[left], methods[right], cfg["names"])
    return results


if __name__ == "__main__":
    parse = argparse.ArgumentParser(description=__doc__)
    parse.add_argument("paired", type=Path)
    parse.add_argument("replay", type=Path)
    parse.add_argument("out", type=Path)
    args = parse.parse_args()
    result = paired(args.paired, args.replay)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for name, report in result["contrasts"].items():
        ns = report["parameters"]["ns"]
        print(name, "n_s", ns["shift_in_sd"], "MCSE", ns["mcse_in_sd"], flush=True)
