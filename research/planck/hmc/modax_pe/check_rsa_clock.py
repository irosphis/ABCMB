"""Re-evaluate the RSA root diagnostic with new time tables and unchanged opacity."""

import argparse
import json
from pathlib import Path

import numpy as np

from .rsa_roots import compare


def retime(table, tau):
    """Replace tau and g/tau. Both g and g/tau_c are independent of the time integral."""
    value = table.copy()
    if tau.shape != table.shape[:-1] or not np.isfinite(tau).all() or np.any(tau[0] <= 0.0):
        raise ValueError("Invalid clock layout or nonpositive conformal time")
    value[..., 0] = tau
    value[0, ..., 2] = table[0, ..., 1] / tau[0]
    value[1:, ..., 2] = (table[1:, ..., 1] - value[0, ..., 2] * tau[1:]) / tau[0]
    return value


def sampled(clock, slopes):
    """Evaluate the native cubic Hermite map from 10,000 clock knots."""
    t = (np.arange(10254) - 3) / 512 - 20.0
    h = 33.0 / 9999.0
    q = np.clip((t + 33.0) / h, 1.0e-6, 9999.0 - 1.0e-6)
    i = np.floor(q).astype(int)
    a = q - i
    return (
        (2 * a**3 - 3 * a**2 + 1.0) * clock[..., i]
        + (a**3 - 2 * a**2 + a) * h * slopes[..., i]
        + (3 * a**2 - 2 * a**3) * clock[..., i + 1]
        + (a**3 - a**2) * h * slopes[..., i + 1]
    )


def prepare(center, pairs, samples, output, use_modax):
    output.mkdir(parents=True, exist_ok=False)
    if use_modax:
        import jax

        from .shared_clock import all_columns

        run = jax.jit(all_columns)

        def make(a):
            return np.asarray(run(a)[0])
    else:
        from .clock_reference import primitive

        def make(a):
            return primitive(a, 8)

    for path in [center, *pairs]:
        with np.load(path) as p, np.load(samples / path.name) as q:
            x = p["x" if "x" in p else "rows"][:, :6]
            np.testing.assert_array_equal(p["k"], q["k"])
            np.testing.assert_array_equal(x, q["x"])
            table = p["table"][..., :4]
            np.testing.assert_allclose(table[..., 0], q["tau"], atol=1.0e-12, rtol=1.0e-12)
            tau = sampled(make(q["coefficients"]), q["slopes"])
            new = retime(table, tau)
            np.savez(output / path.name, table=new, x=x, k=p["k"], cut=p["cut"], saves=p["saves"])
    return compare(output / center.name, [output / p.name for p in pairs])


if __name__ == "__main__":
    parse = argparse.ArgumentParser(description=__doc__)
    parse.add_argument("center", type=Path)
    parse.add_argument("samples", type=Path)
    parse.add_argument("output", type=Path)
    parse.add_argument("pairs", nargs="+", type=Path)
    parse.add_argument("--modax", action="store_true")
    args = parse.parse_args()
    report = prepare(args.center, args.pairs, args.samples, args.output, args.modax)
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report["seed"])
