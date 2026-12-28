"""Separate the effects of changed spectra and changed spectral Jacobians on the force."""

import argparse
import json
from pathlib import Path

import jax
import numpy as np

from score import make_force
from target import build_target


def split(a, b, scale):
    """Exactly split the difference of the two chain rules, symmetrically."""
    def contract(j, g):
        return np.einsum("dijk,ijk->id", j, g)*scale[:6]

    direct = (b["gx"]-a["gx"])*scale
    sky = contract(.5*(b["jac"]+a["jac"]), b["gc"]-a["gc"])
    jac = contract(b["jac"]-a["jac"], .5*(b["gc"]+a["gc"]))
    observed = (b["grad"]-a["grad"])*scale
    np.testing.assert_allclose(observed[:, :6], direct[:, :6]+sky+jac, atol=2.e-8, rtol=1.e-7)
    np.testing.assert_allclose(observed[:, 6:], direct[:, 6:], atol=2.e-8, rtol=1.e-7)
    return dict(direct=direct[:, :6], spectrum=sky, jacobian=jac, total=observed[:, :6],
                nuisance=direct[:, 6:])


def audit(folder, data):
    if jax.default_backend() != "cpu" or not jax.config.x64_enabled:
        raise ValueError("Use the standalone FP64 CPU environment")
    spec = json.loads((Path(__file__).resolve().parents[2]/"nuisance.json").read_text())
    names, _, scale, score, _ = build_target(data, spec)
    force = make_force(score)
    cfg = json.loads((folder/"summary.json").read_text())
    np.testing.assert_array_equal(scale, cfg["scale"])
    batches = cfg["passes"]["dual"]["2"]

    def load(key, index):
        with np.load(folder/f"{key}_dual_2_{index}.npz") as f:
            v = dict(f)
        parts, gx, gc = jax.device_get(force(v["x"], v["c"]))
        np.testing.assert_allclose(parts, v["parts"], rtol=0., atol=2.e-7)
        return dict(**v, gx=gx, gc=gc)

    comparisons = (("native", "chemistry"), ("chemistry", "full"), ("native", "full"),
                   ("full", "extended"), ("full", "compact"))
    report = dict(names=names, scale=scale.tolist(), positions=2*len(batches), comparisons={})
    raw = {f"{k}_to_{v}": [] for k, v in comparisons}
    for i, row in enumerate(batches):
        if row["index"] != i:
            raise ValueError("Missing input pair")
        values = {key: load(key, i) for key in row["methods"]}
        for k, v in comparisons:
            np.testing.assert_array_equal(values[k]["x"], values[v]["x"])
            raw[f"{k}_to_{v}"].append(split(values[k], values[v], scale))
    for key, pieces in raw.items():
        result = report["comparisons"][key] = {}
        for term in pieces[0]:
            delta = np.concatenate([p[term] for p in pieces])
            result[term] = dict(rms=np.sqrt((delta**2).mean(0)).tolist(),
                                mean=delta.mean(0).tolist(),
                                maximum=np.max(abs(delta), axis=0).tolist())
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.source, args.data)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    for name, comp in result["comparisons"].items():
        print(name, {term: round(max(item["rms"]), 6) for term, item in comp.items()})
