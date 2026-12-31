"""Separate optical changes from execution-platform changes on 32 physical positions."""

import argparse
import hashlib
import json
from pathlib import Path

import jax
import numpy as np
from abcmb.utils import bessel
from .time_replay import read, score_pair, stats, report_error


def verified(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("Mismatch in saved predictions")
    with np.load(path, allow_pickle=False) as a:
        return dict(a)


def validate(result, original, ref, grid):
    if (
        result["raw"].shape != (2, 32, 3, 130)
        or original["raw"].shape != result["raw"].shape
        or result["pp"].shape != (32, 3761)
        or result["low"].shape != (32, 3, 36)
        or result["scales"].shape != (32,)
        or np.any(np.abs(result["scales"] - 1) > 0.06)
    ):
        raise ValueError("Wrong replay grid, row count or distance")
    for k in ("idx", "angle", "out"):
        np.testing.assert_array_equal(result[k], grid[k])
    for source in (original, result):
        np.testing.assert_array_equal(source["rows"], ref["rows"])
        if not all(np.isfinite(a).all() for a in source.values()):
            raise ValueError("Nonfinite physical prediction")


def contrast(ref, actual):
    """Components for full and compressed routes separately, measured at the same rows."""

    def parts(r):
        raw = np.asarray(r["parts"])
        return np.stack((raw, raw + np.asarray(r["delta"])))

    if (
        ref["components"] != actual["components"]
        or ref["input_sha256"] != actual["input_sha256"]
        or ref["reconstruction"] != actual["reconstruction"]
        or ref["methods"] != actual["methods"]
    ):
        raise ValueError("Incompatible Planck or input records")
    diff = parts(actual) - parts(ref)
    if diff.shape != (2, 32, 4) or not np.isfinite(diff).all() or np.any(diff[..., 3] != 0):
        raise ArithmeticError("Unmatched rows, invalid scores or prior drift")
    return dict(
        max_abs_component=np.max(abs(diff), axis=1).tolist(),
        max_abs_total=np.max(abs(diff.sum(-1)), axis=1).tolist(),
        rms_total=np.sqrt(np.mean(diff.sum(-1) ** 2, axis=1)).tolist(),
        lowe_changed_scores=np.count_nonzero(diff[..., 2], axis=1).tolist(),
    )


def compare(folder, control, timing, nodes, target, output):
    meta, x, grid = read(folder)
    a = json.loads((control / "scores.json").read_text())
    b = json.loads(timing.read_text())
    paired = b["matched"]
    if (
        any(
            k != meta["source_sha256"]
            for k in (b["stream_sha256"], paired["stream_sha256"], a["source_sha256"])
        )
        or paired["input_sha256"] != meta["input_sha256"]
        or a["input_sha256"] != meta["input_sha256"]
        or paired["count"] != 32
        or paired["width"] != 16
        or b["width"] != 16
        or b["methods"] != a["methods"]
        or b["order"] != ["TT", "TE", "EE"]
    ):
        raise ValueError("Different chain stream, physical positions or ordering")
    original = verified(control / "nodes.npz", a["nodes_sha256"])
    trial = verified(nodes, paired["nodes_sha256"])
    validate(trial, original, x, grid)
    record = stats(meta)
    ell = np.asarray(bessel.table_ells(grid["idx"])).astype(float)
    scaling = ell * (ell + 1) / (2 * np.pi)
    cross = dict(
        methods=b["methods"],
        order=b["order"],
        control_nodes_sha256=a["nodes_sha256"],
        control_score_sha256=hashlib.sha256((control / "scores.json").read_bytes()).hexdigest(),
        potential_relative_l2_max=float(
            np.max(np.linalg.norm(x["pp"] - trial["pp"], axis=1) / np.linalg.norm(x["pp"], axis=1))
        ),
        low=report_error(x["low"], trial["low"]),
        scale_max_abs=float(np.max(abs(x["s"] - trial["scales"]))),
        node_D=[
            report_error(u * scaling, v * scaling)
            for u, v in zip(original["raw"], trial["raw"], strict=True)
        ],
    )
    record.update(
        radial_device=b["device"],
        radial_backend=b["backend"],
        radial_jax=b["jax"],
        cross_execution=cross,
        projection_node_D=report_error(*(trial["raw"] * scaling)),
    )
    score_pair(record, trial, grid, trial["raw"], paired["nodes_sha256"], target)
    cross["planck"] = contrast(a, record)
    output.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    print("Across runs", cross["planck"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("folder", "control", "timing", "nodes", "target", "output"):
        p.add_argument(k, type=Path)
    args = p.parse_args()
    if not jax.config.x64_enabled or jax.default_backend() != "cpu":
        raise ValueError("Use a common CPU FP64 postprocessor")
    compare(**vars(args))
