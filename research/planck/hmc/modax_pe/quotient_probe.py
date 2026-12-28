"""Check two algebraic forms of the two squared denominators with actual GPU JVPs."""

import math

import modax
import numpy as np
from modax._sensitivity import make_second_tangent, make_tangent
from modax._target import cuda, types


def quotients(y, t, p):
    a = math.exp(t)
    k = p[0]
    return (p[1] / (a * a), y[0] / (k * k), p[1] * math.exp(-2.0 * t), (y[0] / k) / k)


def compile_probe():
    first = make_tangent(quotients, 4, 2, 2)
    second = make_second_tangent(quotients, 4, 2, 2)

    @cuda.jit
    def evaluate(q, y, p, seed, out):
        i = cuda.grid(1)
        if i >= q.shape[0]:
            return
        t = q[i, 0]
        x = cuda.local.array(4, types.float32)
        z = q[i, 1:3]
        first(x, y[i], t, p[i], seed[i, :2], 0.0, seed[i, 2:])
        for j in range(4):
            out[i, j] = x[j]
        second(x, y[i], t, p[i], seed[i, :2], 0.0, seed[i, 2:], z, 1.0, z, z, 0.0, z)
        for j in range(4):
            out[i, 4 + j] = x[j]

    return evaluate


def arguments(waves, start):
    """Evaluate both expressions at the physical starts, in original mode order."""
    a = np.asarray(start, np.float32)
    k = np.broadcast_to(waves, a.shape).astype(np.float32)
    if np.any(k <= 0) or not np.all(np.isfinite(k + a)):
        raise ValueError("Invalid mode inputs")
    q = np.zeros((a.size, 3), np.float32)
    q[:, 0] = a.ravel()
    p = np.ones((a.size, 2), np.float32)
    p[:, 0] = k.ravel()
    p[:, 1] = 1e-9
    y = np.ones_like(p)
    seed = np.zeros((a.size, 4), np.float32)
    seed[:, 0] = 1.0
    seed[:, 3] = p[:, 1]
    return q, y, p, seed


def analyze(q, p, seed, output):
    """Compare to closed forms for the seed in arguments(), including an exact zero."""
    t = q[:, 0].astype(np.float64)
    k = p[:, 0].astype(np.float64)
    density = seed[:, 3] * np.exp(-2.0 * t)
    metric = seed[:, 0] / (k * k)
    dt = -2.0 * density
    zero = np.zeros_like(dt)
    expected = np.stack((density, metric, density, metric, dt, zero, dt, zero), -1)
    if output.shape != expected.shape:
        raise ValueError("Wrong derivative shape")
    ok = np.isfinite(output)
    small = np.finfo(np.float32).tiny
    risk = np.stack([np.exp(8.0 * t) < small, k**8 < small], -1)
    rel = np.where(
        ok, np.abs(output - expected) / np.where(expected == 0, 1.0, np.abs(expected)), 0.0
    )
    return dict(
        points=len(q),
        threshold=float(small) ** 0.125,
        order=["density", "metric", "rescaled_density", "divided_metric"],
        nonfinite_per_column=[int(c) for c in (~ok).sum(0)],
        predicted_underflow=[int(v) for v in risk.sum(0)],
        mask_mismatches=[int(v) for v in (risk != ~ok[:, 4:6]).sum(0)],
        first_valid=int(ok[:, :4].all(-1).sum()),
        second_valid=int(ok[:, 4:6].all(-1).sum()),
        rewritten_valid=int(ok[:, 6:].all(-1).sum()),
        max_relative_over_finite_or_absolute_for_zero=rel.max(0).tolist(),
    )


def run(path, folder):
    import json
    from importlib.metadata import version

    if modax.target != "cuda":
        raise RuntimeError("The host backend widens the derivatives to FP64")
    modax.set_precision("single")
    with np.load(path, allow_pickle=False) as data:
        q, y, p, seed = arguments(data["k"], data["start"][0])
    kernel = compile_probe()
    out = np.full((len(q), 8), np.nan, dtype=np.float32)
    kernel[(len(q) + 31) // 32, 32](q, y, p, seed, out)
    report = analyze(q, p, seed, out)
    report["versions"] = {
        x: version(x) for x in ("modax-solvers", "numba-enzyme-cuda", "numba-cuda-mlir")
    }
    folder.mkdir(exist_ok=True, parents=True)
    np.savez(
        folder / "derivatives.npz",
        q=q,
        y=y,
        p=p,
        seed=seed,
        finite=np.isfinite(out),
        values=np.where(np.isfinite(out), out, 0.0),
    )
    (folder / "summary.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    print("Quotients", report, flush=True)
    if report["first_valid"] != len(q) or report["rewritten_valid"] != len(q):
        raise ArithmeticError("Check the actual finite mask")
    if max(report["max_relative_over_finite_or_absolute_for_zero"][6:]) > 1.0e-4:
        raise ArithmeticError("Unexpected derivative residual")


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packed", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.packed, args.out)
