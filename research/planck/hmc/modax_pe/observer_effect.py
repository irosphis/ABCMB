"""Measure the effect of saving five fields and of the early step bound in seeded split chains."""

import argparse
import json
from pathlib import Path

import numpy as np

from .residual_record import read


def load(path):
    out = path / "cuda/out/stream" if (path / "cuda").is_dir() else path / "out/stream"
    log = read(out / "summary.json")
    if (
        log["completed"] != 384
        or log["block"] != 8
        or log["chains"] != 32
        or log["names"][:6] != ["omega_b", "omega_c", "h", "tau", "ln1e10As", "ns"]
        or log["endpoint_lowE"] != "SimAll table"
        or log["lens_reconstruction"]
        or not log["multiple_try"]
        or log["foreground"] != 512
    ):
        raise ValueError("Expected the 32-chain, one-step Planck comparison")
    with np.load(out / "initial.npz") as start:
        init = {k: start[k] for k in ("x", "c", "parts")}
    keys = ("keys", "accepted", "fg_accept", "x")
    pieces = []
    for i in range(48):
        with np.load(out / f"block_{i:04d}.npz") as a:
            pieces.append({k: a[k] for k in keys})
    draws = {key: np.concatenate([p[key] for p in pieces]) for key in keys}
    if draws["x"].shape != (384, 32, 27) or not np.all(np.isfinite(draws["x"])):
        raise ValueError("Invalid kept and rejected states")
    return log, init, draws


def effect(a, b, names):
    """The independent replicate is a pair of chains generated from the same random keys."""
    if a.shape != b.shape or a.shape[1:] != (32, len(names)):
        raise ValueError("Use complete pairs of 32 chains")
    scale = np.std(a, axis=(0, 1), ddof=1)
    if not np.all(scale > 0):
        raise ValueError("Degenerate baseline")
    delta = (b - a).mean(axis=0)
    return {
        n: dict(
            mean_shift=float(d.mean()),
            shift_in_sd=float(d.mean() / s),
            paired_se_in_sd=float(d.std(ddof=1) / np.sqrt(len(d)) / s),
        )
        for n, d, s in zip(names, delta.T, scale, strict=True)
    }


def compare(first, second):
    (left, a, u), (right, b, v) = first, second
    for key in (
        "names",
        "components",
        "lowE_force",
        "seed",
        "frame_rounds",
        "dt",
        "steps",
        "metric_sha256",
        "origin_sha256",
        "endpoint_thermal",
        "phase_precision",
    ):
        if left.get(key) != right.get(key):
            raise ValueError(f"Different {key} across runs")
    if left["pilot_bank"]["sha256"] != right["pilot_bank"]["sha256"]:
        raise ValueError("Pilot bank must match")
    np.testing.assert_array_equal(u["keys"], v["keys"])
    np.testing.assert_array_equal(a["x"], b["x"])
    ell = np.arange(a["c"].shape[-1])
    sky = (b["c"] - a["c"]) * (ell * (ell + 1) / (2 * np.pi))
    moved = u["accepted"] != v["accepted"]
    changed = np.any(u["x"] != v["x"], axis=-1)
    return dict(
        start_max_abs_dl=np.abs(sky).max(axis=(0, 2)).tolist(),
        start_component_max_abs=np.abs(b["parts"] - a["parts"]).max(axis=0).tolist(),
        start_lowe_changes=int(np.count_nonzero(a["parts"][:, 2] != b["parts"][:, 2])),
        changed_decisions=int(moved.sum()),
        changed_production_decisions=int(moved[96:].sum()),
        changed_foregrounds=int(np.count_nonzero(u["fg_accept"][96:] != v["fg_accept"][96:])),
        first_changed_draw=int(np.nonzero(changed)[0][0]) + 1 if changed.any() else None,
        first_changed_decision=int(np.nonzero(moved)[0][0]) + 1 if moved.any() else None,
        parameters=effect(u["x"][96:], v["x"][96:], left["names"]),
    )


def study(paths):
    names = ["weighted164", "direct164", "combined164"]
    data = [load(p) for p in paths]
    if [d[0]["common_grid"]["evolution_profile"]["name"] for d in data] != names:
        raise ValueError("Use weighted, direct and combined profiles in that order")
    # These evaluations use one external posterior bank. They estimate
    # changes of the numerical target at the same physical coordinates.
    bank = read(Path(__file__).with_name("growth-t4.json"))
    if (
        bank["positions"] != 1152
        or bank["input_sha256"]
        != "366ded922ebfdc738b4b9a06d0a285832f0cf412f802989452f273d41d2d68d1"
        or len(bank["runs"]) != 1
    ):
        raise ValueError("Expected the paired T4 replay")
    result = dict(
        profiles=names,
        chains=32,
        kept=288,
        discarded=96,
        seed=data[0][0]["seed"],
        stream_sha256=[x[0]["stream_sha256"] for x in data],
        methods=["observer", "step_bound", "both"],
        observer=compare(data[0], data[1]),
        step_bound=compare(data[1], data[2]),
        both=compare(data[0], data[2]),
        bank_positions=bank["positions"],
        bank_input_sha256=bank["input_sha256"],
    )
    for key, (i, j) in zip(result["methods"], ((0, 1), (1, 2), (0, 2)), strict=True):
        pair = names[i] + "_to_" + names[j]
        same = bank["runs"][0]["paired"][pair]["score"]
        result[key]["fixed"] = {
            k: same[k] for k in ("centered_rms", "max_abs", "changed_simall", "shifts")
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("paths", type=Path, nargs=3)
    a = parser.parse_args()
    a.report.write_text(json.dumps(study(a.paths), indent=2, allow_nan=False) + "\n")
