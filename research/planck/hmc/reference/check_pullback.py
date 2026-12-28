"""Independent finite differences of Planck and the prior with supplied lensed skies.

The first six directions use the stored physical derivative as a direction
in sky space. They test the likelihood pullback only. The 21 other
directions hold the spectra fixed and test the full nuisance dependence.
No values from this diagnostic enter the sampler.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from control import NAMES, check_model, config, get_model, score_supplied
from verify_saved import normalization


def run(model, table):
    meta = json.loads((table.parent / "summary.json").read_text())
    if meta["parameters"] != NAMES or len(NAMES) != 27:
        raise ValueError("The physical and nuisance parameter order must match")
    scales = np.array(meta["scales"])
    steps = (0.1, 0.01, 0.001)
    constant = normalization()
    result = dict(
        table=table.name,
        half_steps=steps,
        names=NAMES,
        scales=scales.tolist(),
        groups=["supplied spectral tangent", "fixed spectrum nuisance"],
        smooth=["Plik", "Commander", "prior"],
        rows=[],
    )
    with np.load(table, allow_pickle=False) as raw:
        rows, cube, jac, grad, center = (raw[k] for k in ("rows", "c", "jac", "grad", "parts"))
        np.testing.assert_array_equal(raw["gx"][:, 6:], grad[:, 6:])
    if jac.shape != (6, len(rows), 4, 2509) or grad.shape != rows.shape:
        raise ValueError("Expected six physical sky directions and a joint score")
    if not all(np.isfinite(a).all() for a in (rows, cube, jac, grad, center, scales)):
        raise ArithmeticError("Nonfinite test data")

    def terms(x, c):
        lp = model.logprior(dict(zip(NAMES, x, strict=True))) - constant
        values = np.r_[score_supplied(model, x, c), lp]
        if not np.isfinite(values).all():
            raise ArithmeticError("A finite-difference evaluation failed")
        return values

    for b, x in enumerate(rows):
        base = terms(x, cube[b])
        np.testing.assert_allclose(base, center[b], atol=1.0e-8, rtol=0.0)
        delta = np.empty((len(steps), len(NAMES), 4))
        for i, scale in enumerate(scales):
            for j, r in enumerate(steps):

                def evaluate(sign):
                    h = r * scale * sign
                    pos = x.copy()
                    pos[i] += h
                    cl = cube[b] if i >= 6 else cube[b] + h * jac[i, b]
                    return terms(pos, cl)

                delta[j, i] = evaluate(1) - evaluate(-1)
        actual = delta / (2 * np.asarray(steps)[:, None, None])
        expected = grad[b] * scales
        error = actual[..., [0, 1, 3]].sum(-1) - expected
        result["rows"].append(
            dict(
                scaled_smooth_gradient=expected.tolist(),
                scaled_smooth_error=error.tolist(),
                delta_lowE=delta[..., 2].tolist(),
                scaled_components=actual[..., [0, 1, 3]].tolist(),
            )
        )
    err = np.array([row["scaled_smooth_error"] for row in result["rows"]])
    result["peak_abs_scaled"] = {
        label: np.abs(err[..., sl]).max(axis=(0, 2)).tolist()
        for label, sl in (("sky", slice(0, 6)), ("nuisance", slice(6, None)))
    }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("table", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    model = get_model(config(args.data))
    try:
        check_model(model)
        data = run(model, args.table)
    finally:
        model.close()
    args.out.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")
    print(data["peak_abs_scaled"])
