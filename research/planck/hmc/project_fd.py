"""Separate the spectral tangent discrepancy from the nonlinearity of a finite step."""
import argparse
import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np
from target import build_target
from score import make_force


def project(folder, data):
    m = json.loads((folder / "summary.json").read_text())
    source = Path(__file__).resolve().parent
    spec = source / "nuisance.json"
    if not spec.exists():
        spec = source.parent / "nuisance.json"
    names, _, scale, score, _ = build_target(data, json.loads(spec.read_text()))
    assert names == m["names"]
    with np.load(folder / "seed.npz") as start:
        x = start["x"]
        c = start["c"]
        jac = start["jac"][:, 0]
        saved = start["force"][0, :6] * scale[:6]
    _, direct, weights = make_force(score)(jnp.asarray(x), jnp.asarray(c))
    weights = np.asarray(weights)[0]
    grad = np.asarray(direct)[0, :6]
    ell = np.arange(c.shape[-1])
    dl = ell * (ell + 1) / (2 * np.pi)
    info = {}
    for i, name in enumerate(names[:6]):
        with np.load(folder / f"fd_{i}.npz") as fd:
            h = float(fd["step"])
            np.testing.assert_allclose(fd["x"].mean(axis=0), x[0], atol=1e-12, rtol=0)
            tangent = (fd["c"][0] - fd["c"][1]) / (2 * h)
            parts = fd["parts"][:, [0, 1, 3]].sum(axis=1)
        full_fd = (parts[0] - parts[1]) * scale[i] / (2 * h)
        projected = (grad[i] + (weights * tangent).sum()) * scale[i]
        residual = jac[i] - tangent
        by_ell = (weights * residual).sum(axis=0) * scale[i]
        np.testing.assert_allclose(projected + by_ell.sum(), saved[i], atol=1e-8, rtol=0)
        metrics = {}
        for k, label in enumerate(("TT", "EE", "BB", "TE")):
            error = residual[k] ** 2
            metrics[label] = dict(
                largest_absolute_Cl_error_ell=int(error.argmax()),
                fraction_of_squared_Cl_error_below_30=float(error[:30].sum() / error.sum()),
                relative_Dl_l2=float(np.linalg.norm(dl * residual[k]) / np.linalg.norm(dl * tangent[k])),
            )
        info[name] = dict(
            ad=float(saved[i]),
            projected_fd=float(projected),
            full_fd=float(full_fd),
            spectral_difference_below_30=float(by_ell[:30].sum()),
            spectral_difference_from_30=float(by_ell[30:].sum()),
            spectral_difference_total=float(by_ell.sum()),
            projected_minus_full=float(projected - full_fd),
            spectra=metrics,
        )
    return info


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--data", type=Path, default=Path("data"))
    args = p.parse_args()
    values = project(args.folder, args.data)
    (args.folder.parent / "projection.json").write_text(
        json.dumps(values, indent=2, allow_nan=False) + "\n"
    )
    for name, v in values.items():
        print(name, v["spectral_difference_total"], v["projected_minus_full"])
