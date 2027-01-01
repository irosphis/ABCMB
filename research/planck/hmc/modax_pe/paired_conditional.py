"""Re-evaluate sixteen analytic conditional means at both saved skies."""

import argparse
import json
from pathlib import Path
import jax
import numpy as np

from foreground import conditional
from .foreground_audit import ACTIVE, SELECTED, means


def evaluate(source, paired, data, out):
    s = json.loads((source / "summary.json").read_text())
    cfg = json.loads((paired / "config.json").read_text())
    spec = json.loads((Path(__file__).parents[2] / "nuisance.json").read_text())
    if cfg["level"] != "base" or cfg["names"] != s["names"] or cfg["chains"] != 32:
        raise ValueError("Require matching banded histories and CLASS base trajectories")
    prepare, lo, hi, _ = conditional(data, s["names"], np.array(s["center"]), spec)
    np.testing.assert_array_equal(np.where(np.isfinite(lo))[0], ACTIVE)
    np.testing.assert_array_equal(np.asarray(lo)[ACTIVE], np.zeros(8))
    np.testing.assert_array_equal(np.asarray(hi)[ACTIVE], [200, 1, 10, 10, 400, 400, 400, 400])
    get = jax.jit(prepare)
    rows = []
    for p in sorted(paired.glob("row_*.npz")):
        with np.load(p, allow_pickle=False) as points:
            x = points["x"]
            terms = points["cobaya"] - points["abcmb"]
            left = tuple(map(np.asarray, get(x, points["sky"])))
            right = tuple(map(np.asarray, get(x, points["c"])))
            np.testing.assert_allclose(left[1], right[1], rtol=1.0e-10, atol=2.0e-10)
            values = [means(chol, mu, x) for mu, chol in (left, right)]
            rows.append((x, terms[:, :3].sum(-1), *values))
    if len(rows) != 36:
        raise ValueError("Missing a paired group")
    keys = ("x", "log_ratio", "source", "destination")
    record = {k: np.stack(v) for k, v in zip(keys, zip(*rows, strict=True), strict=True)}
    if any(not np.isfinite(v).all() for v in record.values()):
        raise ArithmeticError("Invalid conditional projection")
    np.savez_compressed(out, names=np.array(s["names"])[9 + SELECTED], **record)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "paired", "data", "output"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    if jax.default_backend() != "cpu" or not jax.config.x64_enabled:
        raise ValueError("Use the CPU JAX environment in double precision")
    evaluate(a.source, a.paired, a.data, a.output)
