"""Check the compact Schur solve on 154 physical Jacobians and three step sizes."""

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from abcmb.utils.fixediter_kvaerno5 import (
    hierarchy_apply,
    hierarchy_dropped,
    hierarchy_factor,
    jacobian_structure,
    structured_inverse,
)


def results():
    d = np.load("layout.npz")
    n = len(d["pattern"])
    tails = tuple(map(tuple, d["tails"].tolist()))
    jac = d["jac"].reshape(-1, n, n)
    layout = jacobian_structure(d["pattern"])
    ignore = hierarchy_dropped(n, tails)
    assert not np.any(d["pattern"] & ignore)
    assert np.max(abs(jac[:, ignore])) == 0
    rng = np.random.default_rng(850196)
    rhs = rng.standard_normal((len(jac), n))

    @jax.jit
    @jax.vmap
    def solve(M, b):
        f = hierarchy_factor(M, tails)
        ref = structured_inverse(M, layout) @ b
        return hierarchy_apply(f, b, tails), ref

    rows = []
    for step in [0.0001, 0.001, 0.01]:
        M = np.eye(n) - 0.26 * step * jac
        x, ref = map(np.asarray, solve(M, rhs))
        exact = np.linalg.solve(M, rhs[:, :, None])[:, :, 0]

        def rel(a, b):
            return float(np.max(np.linalg.norm(a - b, axis=1) / np.linalg.norm(b, axis=1)))

        def residual(a):
            num = np.linalg.norm((M @ a[:, :, None])[:, :, 0] - rhs, axis=1)
            den = np.linalg.norm(M, axis=(1, 2)) * np.linalg.norm(a, axis=1) + np.linalg.norm(
                rhs, axis=1
            )
            return float(np.max(num / den))

        row = dict(
            dt=step,
            compact_vs_solve=rel(x, exact),
            base_vs_solve=rel(ref, exact),
            compact_vs_base=rel(x, ref),
            compact_backward=residual(x),
            base_backward=residual(ref),
        )
        rows.append(row)
        print(row, flush=True)
        assert np.isfinite(x).all() and residual(x) < 1e-10
    size = sum(a.size for a in hierarchy_factor(jnp.eye(n), tails))
    return dict(
        device=jax.devices()[0].device_kind,
        n=n,
        samples=len(jac),
        core=d["core"].tolist(),
        tails=tails,
        inverse_entries=n * n,
        factor_entries=size,
        measurements=rows,
    )


if __name__ == "__main__":
    Path("linear-solve.json").write_text(json.dumps(results(), indent=2, allow_nan=False))
