"""Quantify the momentum response to a changed physical score at fixed positions."""

import argparse
import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from .compare_disco import records
from .measure import digest
from .pilot_metric import pilot
from .split_hmc import physical_pullback


def statistics(values):
    if not np.isfinite(values).all():
        raise ArithmeticError("Nonfinite force statistic")
    return dict(
        median=float(np.median(values)),
        p95=float(np.percentile(values, 95)),
        max=float(np.max(values)),
        rms=float(np.sqrt(np.mean(values**2))),
    )


def compare(a, b, dt, excluded):
    """Common split-flow terms cancel in the kick difference at fixed z."""
    if a.shape != b.shape or a.ndim != 2 or a.shape[1] != 27 or not 0 < excluded <= len(a):
        raise ValueError("Expected matching 27-dimensional forces and a held-out prefix")
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("Expected a positive integration interval")
    norm = np.linalg.norm(a, axis=-1)
    if np.any(norm <= 0):
        raise ArithmeticError("Relative error is undefined for zero reference forces")
    error = np.linalg.norm(b - a, axis=-1)
    return dict(
        relative_all27=statistics(error / norm),
        momentum_l2=statistics(dt * error),
        momentum_rms_per_component=statistics(dt * error / np.sqrt(a.shape[1])),
        held_out_momentum_l2=statistics(dt * error[:excluded]),
    )


def run(data, positions, reference, test, out, dt, chains, metric=None):
    from dynamics import amplitude_coordinates, coordinates
    from target import build_target

    spec = json.loads((Path(__file__).parents[2] / "nuisance.json").read_text())
    names, center, scale, _, _ = build_target(data, spec)
    encode, decode = amplitude_coordinates(*coordinates(names, center, scale, spec), center, scale)
    start, base, _, info = pilot(positions, encode, names, chains)
    root = base
    label = "pilot covariance only"
    if metric is not None:
        with np.load(metric, allow_pickle=False) as z:
            np.testing.assert_allclose(base, z["pilot_root"], rtol=0, atol=1e-11)
            np.testing.assert_allclose(start, z["x"], rtol=0, atol=1e-11)
            np.testing.assert_allclose(scale, z["scale"], rtol=0, atol=1e-14)
            root = z["root"]
        contraction = np.linalg.solve(base, root)
        if np.linalg.norm(contraction, 2) > 1 + 1e-10:
            raise ValueError("Unexpected curvature expansion")
        label = "fixed split metric"
    cfg = json.loads((test / "summary.json").read_text())
    if names != cfg["names"] or not np.array_equal(scale, cfg["scales"]):
        raise ValueError("Mismatched model")

    def get(folder, tag):
        return records(folder, [f"{tag}_{i:03d}" for i in range(6)], ["rows", "grad", "secant"])

    left = get(reference, "full")
    rows = left["rows"].reshape(-1, len(names))
    np.testing.assert_allclose(start, rows[:chains], atol=1e-12, rtol=0)
    shift = jnp.asarray(encode(rows))
    got, _, transform = physical_pullback(
        jnp.zeros_like(shift), jnp.asarray(root), lambda q: decode(q + shift)
    )
    np.testing.assert_allclose(got, rows, atol=1e-11, rtol=1e-13)

    def physical_scores(record):
        for key, force in (
            ("smooth", record["grad"]),
            ("guided", record["grad"] + record["secant"]),
        ):
            yield key, np.asarray(transform(jnp.asarray(force.reshape(rows.shape))))

    target = dict(physical_scores(left))
    result = dict(
        reference="forcesdouble/full", root=label, sha256=digest(root), pilot=info, dt=dt, arms={}
    )
    tags = ["dual"]
    for family in ("jacobians", "ordering"):
        if family in cfg and "end" in cfg[family]:
            tags.extend(f"{family}_{key}" for key in cfg[family]["settings"])
    for tag in tags:
        right = get(test, tag)
        np.testing.assert_array_equal(left["rows"], right["rows"])
        result["arms"][tag] = {
            key: compare(target[key], current, dt, info["excluded"])
            for key, current in physical_scores(right)
        }
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "positions", "reference", "test", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--metric", type=Path)
    parser.add_argument("--dt", type=float, required=True)
    parser.add_argument("--chains", type=int, choices=(2, 4, 8, 16), required=True)
    run(**vars(parser.parse_args()))
