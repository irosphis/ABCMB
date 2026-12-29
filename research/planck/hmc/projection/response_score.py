"""Score each archived full-angle sky with the complete 27-parameter Planck target."""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from score import make_force, pullback
from target import build_target


def compare(root, data):
    if not jax.config.x64_enabled or jax.default_backend() != "cpu":
        raise ValueError("Use a separate FP64 CPU process")
    spec = json.loads((Path(__file__).parents[2] / "nuisance.json").read_text())
    _, _, scale, score, _ = build_target(data, spec)
    force = jax.jit(make_force(score))

    def read(key):
        with np.load(root / (key + ".npz"), allow_pickle=False) as f:
            rows, c, jac = (jnp.asarray(f[k]) for k in ("rows", "c", "jac"))
        parts, gx, gc = force(rows, c)
        grad = pullback(gx, gc, jac)
        if not all(bool(jnp.isfinite(v).all()) for v in (rows, c, jac, parts, grad)):
            raise ArithmeticError("Invalid physical input or gradient")
        np.savez(root / (key + "-scored.npz"), rows=rows, c=c, parts=parts, grad=grad)
        return rows, jac, parts, grad, gx, gc

    x, _, base, g, gx, gc = read("base")
    y, dy, alt, g1, _, _ = read("response")
    np.testing.assert_array_equal(x, y)

    def norm(v):
        return np.linalg.norm(np.asarray(v)[:, :6] * scale[:6], axis=1)

    rel = norm(g1 - g) / norm(g)
    fixed = norm(pullback(gx, gc, dy) - g) / norm(g)
    report = dict(
        scales=scale[:6].tolist(),
        dterms=(alt - base).tolist(),
        force_relative=rel.tolist(),
        fixed_relative=fixed.tolist(),
    )
    (root / "score.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("data", type=Path)
    a = p.parse_args()
    print(compare(a.out, a.data))
