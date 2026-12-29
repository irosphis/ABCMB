"""Attribute a physical gradient change to theory columns and to likelihood response."""

import argparse
import json
from pathlib import Path

import numpy as np

from .compare_disco import records


def contribution(j1, j2, u1, u2):
    """Return mode-by-mode contributions with a symmetric split of the mixed term."""
    if j1.shape != j2.shape or j1.shape[1:] != u1.shape or u1.shape != u2.shape:
        raise ValueError("Incompatible Jacobian and spectral cotangent shapes")
    return ((j2 + j1) * (0.5 * (u2 - u1))[None], (j2 - j1) * (0.5 * (u2 + u1))[None])


def summarize(a, b, direct, scale):
    """Orthogonal projections onto the actual force shift add to one, including cancellations."""
    y = np.stack([a.sum((-2, -1)).T, b.sum((-2, -1)).T, direct])
    change = y.sum(0)
    scaled = y * scale
    total = scaled.sum(0)
    energy = np.sum(total**2)
    if not np.isfinite(energy) or energy == 0:
        raise ValueError("Need a finite nonzero score difference")
    out = {}
    for i, name in enumerate(("likelihood_response", "theory_jacobian", "explicit")):
        v = scaled[i]
        out[name] = dict(
            projection=float(np.sum(v * total) / energy),
            relative_l2=float(np.linalg.norm(v) / np.sqrt(energy)),
            mean_scaled=v.mean(0).tolist(),
            rms_scaled=np.sqrt(np.mean(v**2, axis=0)).tolist(),
        )
    out["total"] = dict(
        mean_scaled=total.mean(0).tolist(),
        rms_scaled=np.sqrt(np.mean(total**2, axis=0)).tolist(),
        shifts=change.tolist(),
    )
    return out


def load(folder, prefix, columns):
    raw = records(folder, [prefix + "_000"], ["rows", "grad", "c", "parts"])
    pieces = []
    for i in (0, 4):
        with np.load(folder / f"{columns}_{i}.npz", allow_pickle=False) as f:
            pieces.append(f["jac"])
    jac = np.concatenate(pieces, axis=1)
    if jac.shape != (6, 8, 4, 2509) or not np.isfinite(jac).all():
        raise ArithmeticError("Expected all six physical columns at the initial eight rows")
    return raw, jac


def report(root, data, selection="double"):
    import jax

    from score import make_force
    from target import build_target

    if jax.default_backend() != "cpu" or not jax.config.x64_enabled:
        raise ValueError("Select the FP64 CPU JAX scoring process")
    spec = json.loads((Path(__file__).parents[2] / "nuisance.json").read_text())
    names, _, scales, score, _ = build_target(data, spec)
    force = make_force(score)
    left = root / ("forces" + selection)
    meta = json.loads((left / "summary.json").read_text())
    if list(names) != meta["names"] or meta["lens_reconstruction"]:
        raise ValueError("Physical target mismatch")
    scale = np.asarray(scales[:6])
    np.testing.assert_array_equal(scale, meta["scales"][:6])
    a, j1 = load(left, "full", "columns_full")
    b, j2 = load(root / "disco", "dual", "columns")
    np.testing.assert_array_equal(a["rows"], b["rows"])

    def contract(row, j):
        terms, g, u = map(np.asarray, force(row["rows"], row["c"]))
        np.testing.assert_allclose(terms, row["parts"], atol=1.0e-7, rtol=0.0)
        true = g[:, :6] + np.einsum("dbcl,bcl->bd", j, u)
        err = np.max(abs(true - row["grad"][:, :6]) * scale)
        if err > 1.0e-6:
            raise ArithmeticError(f"CPU reconstruction disagrees with the T4 force by {err}")
        return u, g[:, :6], float(err)

    l, gl, e1 = contract(a, j1)
    r, gr, e2 = contract(b, j2)
    first, second = contribution(j1, j2, l, r)
    attribution = summarize(first, second, gr - gl, scale)
    delta = b["grad"][:, :6] - a["grad"][:, :6]
    np.testing.assert_allclose(
        np.asarray(attribution["total"]["shifts"]) * scale, delta * scale, atol=2.0e-6, rtol=0.0
    )
    norm = np.sum((delta * scale) ** 2)

    def decompose(term):
        wave = np.einsum("dbcm,bd,d->cm", term, delta, scale**2) / norm
        cuts = (2, 30, 500, 1000, 1500, 2000, 2509)
        return {f"{i}-{j - 1}": wave[:, i:j].sum(1).tolist() for i, j in zip(cuts, cuts[1:])}

    ell = np.arange(2509)
    weight = ell * (ell + 1) / (2 * np.pi)

    def jnorm(j):
        return np.linalg.norm((j * weight).reshape(6, 8, -1), axis=-1)

    return dict(
        positions=a["rows"][:, :6].tolist(),
        abcmb=selection,
        change="DISCO minus ABCMB, full moving projection",
        parameters=names[:6],
        channels=["TT", "EE", "BB", "TE"],
        scales=scale.tolist(),
        max_scaled_replay=[e1, e2],
        decomposition=attribution,
        by_multipole=dict(likelihood_response=decompose(first), theory_jacobian=decompose(second)),
        relative_D_ell_column_l2=(jnorm(j2 - j1) / jnorm(j1)).tolist(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--precision", choices=("double", "single"), default="double")
    args = p.parse_args()
    result = report(args.root, args.data, args.precision)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for k in ("likelihood_response", "theory_jacobian", "explicit"):
        c = result["decomposition"][k]
        print(k, c["projection"], c["relative_l2"])
