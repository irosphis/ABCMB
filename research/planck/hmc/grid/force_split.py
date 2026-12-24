"""Attribute the force difference at fixed physical positions using CPU clipy."""

import argparse
import json
from pathlib import Path

import jax
import numpy as np

from dynamics import coordinates
from measure import collect, metadata
from score import make_force
from target import build_target


def gradient(data, force, scale):
    scores = []
    for i in range(0, len(data["x"]), 2):
        pos = slice(i, i + 2)
        parts, direct, gc = map(np.asarray, force(data["x"][pos], data["c"][pos]))
        np.testing.assert_allclose(parts, data["parts"][pos], atol=2e-6, rtol=0)
        np.testing.assert_array_equal(direct[:, :6], 0)
        expected = contract(data["jac"][:, pos], gc, scale)
        np.testing.assert_allclose(expected, data["force"][pos, :6] * scale[:6],
                                   atol=1e-7, rtol=0)
        scores.append(gc)
    return np.concatenate(scores)


def contract(jac, score, scale):
    return np.einsum("dijk,ijk->id", jac, score) * scale[:6]


def plik_split(new, old, g1, g0, evaluate):
    """Isolate Plik by its multipole range and verify against public likelihood calls."""
    # Commander ends at ell=29. SimAll contributes no gradient to this force.
    dc = (new["c"] - old["c"])[:, :, 30:]
    contribution = dc * (g0 + g1)[:, :, 30:] / 2
    d2 = -(dc * (g1 - g0)[:, :, 30:]).sum(axis=(1, 2))
    c_mid = (new["c"] + old["c"]) / 2
    mid = []
    for i in range(0, len(c_mid), 2):
        window = slice(i, i + 2)
        parts, _, _ = evaluate(new["x"][window], c_mid[window])
        mid.extend(np.asarray(parts)[:, 0])
    a, b = new["parts"][:, 0], old["parts"][:, 0]
    by_spectrum = contribution.sum(axis=2)
    np.testing.assert_allclose(by_spectrum.sum(axis=1), a - b, rtol=0, atol=2e-8)
    np.testing.assert_allclose(d2, 8 * np.asarray(mid) - 4 * (a + b), rtol=0, atol=2e-8)
    assert np.all(d2 >= -1e-12)
    edges = [30, 500, 1000, 1500, 2000, 2509]
    by_band = np.stack([contribution[:, :, lo-30:hi-30].sum(axis=(1, 2))
                        for lo, hi in zip(edges, edges[1:])], axis=1)
    return dict(
        distance=np.sqrt(np.maximum(d2, 0)).tolist(),
        delta_by_spectrum=by_spectrum.tolist(),
        ell_edges=edges,
        delta_by_band=by_band.tolist(),
    )


def split(trial, ref, scores, scale, dx, root, evaluate):
    new, g1 = scores[trial]
    old, g0 = scores[ref]
    np.testing.assert_array_equal(new["x"], old["x"])
    j1, j0 = new["jac"], old["jac"]
    via_spectra = contract((j0 + j1) / 2, g1 - g0, scale)
    via_jac = contract(j1 - j0, (g1 + g0) / 2, scale)
    delta = new["force"] - old["force"]
    np.testing.assert_allclose(via_spectra + via_jac, delta[:, :6] * scale[:6],
                               atol=2e-7, rtol=0)

    def norms(a):
        return np.linalg.norm(a, axis=1).tolist()

    total = delta[:, :6] * scale[:6]
    return dict(
        plik=plik_split(new, old, g1, g0, evaluate),
        rms_via_spectra=float(np.sqrt(np.mean(via_spectra ** 2))),
        rms_via_jac=float(np.sqrt(np.mean(via_jac ** 2))),
        rms_total=float(np.sqrt(np.mean(total ** 2))),
        max_absolute_scaled=float(np.max(np.abs(total))),
        per_point_l2_via_spectra=norms(via_spectra),
        per_point_l2_via_jac=norms(via_jac),
        per_point_l2_ref=norms(old["force"][:, :6] * scale[:6]),
        per_point_l2_total=norms(total),
        per_point_l2_all_whitened=norms((delta * dx) @ root),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--output", type=Path, default=Path("force_split.json"))
    p.add_argument("--include-dense", action="store_true")
    args = p.parse_args()
    assert jax.default_backend() == "cpu" and jax.config.x64_enabled
    spec = json.loads((Path(__file__).resolve().parents[2] / "nuisance.json").read_text())
    names, center, scale, score, _ = build_target(args.data, spec)
    encode, decode = coordinates(names, center, scale, spec)
    evaluate = make_force(score)
    control = metadata(args.root / "control")
    assert names == control["names"]
    np.testing.assert_array_equal(scale, control["scale"])
    with np.load(args.root / "control" / "metric.npz") as f:
        root = f["root"]
    scores = {}
    for label in ["control", "sparse"] + (["dense"] if args.include_dense else []):
        batch = collect(args.root, label, metadata(args.root / label), control)
        scores[label] = batch, gradient(batch, evaluate, scale)
    x = scores["control"][0]["x"]
    dx = np.asarray(decode(encode(x))[2])
    comparisons = [("sparse", "control")]
    if args.include_dense:
        comparisons.extend([("dense", "control"), ("sparse", "dense")])
    results = {f"{new}_vs_{old}": split(new, old, scores, scale, dx, root, evaluate)
               for new, old in comparisons}
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    for name, result in results.items():
        print(name, {k: v for k, v in result.items() if k.startswith("rms_")})


if __name__ == "__main__":
    main()
