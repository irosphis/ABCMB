"""Propagate full-angle FP64 rearrangement errors through the Planck target."""

import argparse
import hashlib
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from target import build_target

from score import make_force, pullback

from .angular_bench import HEADER


def compare(source, data, output):
    if not jax.config.x64_enabled or jax.default_backend() != "cpu":
        raise ValueError("Use a separate FP64 CPU process")
    timing = json.loads((source / "timings.json").read_text())
    if timing["inputs_sha256"] != HEADER:
        raise ValueError("Unmatched input")
    spec = json.loads((Path(__file__).parents[2] / "nuisance.json").read_text())
    _, _, scale, score, _ = build_target(data, spec)
    evaluate = make_force(score)
    output.mkdir(parents=True, exist_ok=True)
    report = {
        "timings_sha256": hashlib.sha256((source / "timings.json").read_bytes()).hexdigest(),
        "scales": scale[:6].tolist(),
    }
    rows = None
    value_terms = {}
    methods = list(timing["value"])
    if set(methods) != set(timing["joint"]) or "control" not in methods:
        raise ValueError("Incomplete angle experiment")
    methods.remove("control")
    for mode in ("value", "joint"):
        stats = report[mode] = {}
        for key in ("control", *methods):
            file = f"{mode}-{key}.npz"
            with np.load(source / file, allow_pickle=False) as f:
                x, c = f["rows"], f["c"]
                jac = f["jac"] if mode == "joint" else None
            if rows is None:
                rows = x
            np.testing.assert_array_equal(x, rows)
            if x.shape != (2, 27) or c.shape != (2, 4, 2509) or np.any(c[..., :2]):
                raise ValueError(file)
            parts, gx, gc = evaluate(jnp.asarray(x), jnp.asarray(c))
            dump = {"c": c, "parts": parts, "rows": x}
            if key == "control":
                base, bx, bc = parts, gx, gc
            dv = np.asarray(parts - base)
            delta = stats[key] = {
                "delta_terms": dv.tolist(),
                "max_abs_total": float(abs(dv.sum(axis=-1)).max()),
                "different_lowe": int(np.count_nonzero(dv[:, 2])),
            }
            if jac is None:
                value_terms[key] = np.asarray(parts)
            else:
                if jac.shape != (6, *c.shape):
                    raise ValueError(file)
                force = pullback(gx, gc, jnp.asarray(jac))
                if key == "control":
                    g0 = force

                def norm(a):
                    return np.linalg.norm(np.asarray(a)[:, :6] * scale[:6], axis=1)

                change = np.asarray(parts) - value_terms[key]
                delta.update(
                    scaled_force_relative=(norm(force - g0) / norm(g0)).tolist(),
                    scaled_fixed_relative=(norm(pullback(bx, bc, jac) - g0) / norm(g0)).tolist(),
                    max_abs_vs_value=float(abs(change).max()),
                    different_lowe_vs_value=int(np.count_nonzero(change[:, 2])),
                )
                dump["grad"] = force
            if not all(np.isfinite(v).all() for v in dump.values()):
                raise ArithmeticError(file)
            np.savez(output / file, **dump)
    (output / "scores.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    result = compare(a.source, a.data, a.output)
    for mode in ("value", "joint"):
        for name, row in result[mode].items():
            print(mode, name, row["max_abs_total"], row.get("scaled_force_relative", []))
