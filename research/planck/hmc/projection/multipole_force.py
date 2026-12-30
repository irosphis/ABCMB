"""Exercise optical derivatives on two physical skies before the nonlinear angular transform."""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
from score import make_force, pullback
from target import build_target

from . import angular
from .angular_bench import HEADER, projection
from .multipoles import matrix


def sparse_values(data, nodes, ell):
    """Recover the original node values from the overdetermined linear cubic image."""
    base = matrix(nodes, ell, degree=3, dl=False)
    # All but the final knot are present verbatim. Only the last ordinate
    # must be recovered, with its known coefficient at the last multipole.
    if nodes[-2] >= ell[-1] or nodes[-1] <= ell[-1] or abs(base[-1, -1]) < 0.25:
        raise ValueError("Expected one stable outer node")
    known = data[..., nodes[:-1] - ell[0]]
    last = (data[..., -1] - known @ base[-1, :-1]) / base[-1, -1]
    restored = np.concatenate((known, last[..., None]), axis=-1)
    error = np.abs(restored @ base.T - data)
    relative = error.max(axis=-1) / np.maximum(np.abs(data).max(axis=-1), np.finfo(np.float64).tiny)
    if not np.isfinite(relative).all() or relative.max() > 5.0e-13:
        raise ArithmeticError("Input does not lie in the native cubic image")
    return restored, float(relative.max())


def evaluate(inputs, data, output):
    from abcmb.utils import bessel

    if not jax.config.x64_enabled or hashlib.sha256(inputs.read_bytes()).hexdigest() != HEADER:
        raise ValueError("Use the original physical angular inputs with JAX x64")
    nodes = np.asarray(bessel.table_ells(bessel.table_indices(2, 3762)))
    ell = np.arange(2, 3763)
    with np.load(inputs, allow_pickle=False) as f:
        full, rows, mu, w, nout = (f[k] for k in ("spectra", "rows", "mu", "weight", "nout"))
    raw, error = sparse_values(full[:, :, :3], nodes, ell)
    if full.shape != (7, 2, 4, 3761) or int(nout) != 2507 or rows.shape != (2, 27):
        raise ValueError("Incomplete angular inputs")
    ss = SimpleNamespace(
        lensing_mus=jnp.asarray(mu),
        lensing_ws=jnp.asarray(w),
        lensing_ells=jnp.asarray(ell),
        l_top=3762,
    )
    spec = json.loads((Path(__file__).parents[2] / "nuisance.json").read_text())
    names, _, scale, score, _ = build_target(data, spec)
    force = make_force(score)
    geom = jax.block_until_ready(angular.geometry(ss))
    value = projection("control", False, int(nout))
    dual = projection("control", True, int(nout))
    output.mkdir(exist_ok=False)
    report = dict(
        source=HEADER,
        directions=names[:6],
        scales=scale[:6].tolist(),
        restoration_max=error,
        methods={},
        device=jax.devices()[0].device_kind,
    )

    def score_at(perturbed, position):
        (c,) = value(geom, jnp.asarray(perturbed[None]))
        return np.asarray(force(jnp.asarray(position), c)[0])[:, [0, 1, 3]].sum(axis=-1)

    for label, dl in (("native", None), ("quintic", False), ("weighted", True)):
        current = full.copy()
        if dl is not None:
            current[:, :, :3] = np.asarray(
                jnp.matmul(raw, matrix(nodes, ell, dl=dl).T, precision="highest")
            )
        c, jac = dual(geom, jnp.asarray(current))
        parts, gx, gc = force(jnp.asarray(rows), c)
        g = np.asarray(pullback(gx, gc, jac))[:, :6] * scale[:6]
        if not np.isfinite(g).all() or not np.isfinite(parts).all():
            raise ArithmeticError("Nonfinite angular force or Planck term")
        np.savez(output / f"{label}.npz", rows=rows, c=c, jac=jac, parts=parts, scaled=g)
        if dl is None:
            g0, reference = g, np.asarray(parts)
        ratio = np.linalg.norm(g - g0, axis=1) / np.linalg.norm(g0, axis=1)
        info = dict(
            relative_change=ratio.tolist(), delta_terms=(np.asarray(parts) - reference).tolist()
        )
        report["methods"][label] = info
        print(label, ratio, flush=True)
        if dl is None:
            continue
        tests = []
        # Hold the input derivative fixed. This tests the optical stage plus
        # the smooth Planck score, not an end-to-end secant of the ODE.
        for step in (0.08, 0.02, 0.005):
            estimate = np.zeros_like(g)
            for j in range(6):
                shift = np.zeros_like(rows)
                shift[:, j] = step * scale[j]
                delta = current[j + 1] * (step * scale[j])
                a = score_at(current[0] + delta, rows + shift)
                b = score_at(current[0] - delta, rows - shift)
                estimate[:, j] = (a - b) / (2 * step)
            if not np.isfinite(estimate).all():
                raise ArithmeticError("Nonfinite optical secant")
            residual = np.abs(estimate - g)
            rel = np.linalg.norm(estimate - g, axis=1) / np.linalg.norm(g, axis=1)
            tests.append(
                dict(
                    step=step,
                    max_abs_per_coordinate=residual.max(axis=0).tolist(),
                    relative_l2=rel.tolist(),
                )
            )
            print(label, step, rel, flush=True)
        info["secants"] = tests
    (output / "check.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("inputs", "data", "output"):
        p.add_argument(arg, type=Path)
    args = p.parse_args()
    evaluate(args.inputs, args.data, args.output)
