"""Independently reconstruct the GPU trajectory and lowE MH test with NumPy and CPU clipy."""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import expit
from score import make_force

from target import HIGH, LOW, build_target


def run(out, data, report_path=None):
    meta = json.loads((out / "summary.json").read_text())
    spec = json.loads(Path(__file__).resolve().parents[1].joinpath("nuisance.json").read_text())
    names, center, scale, score, _ = build_target(data, spec)
    assert names == meta["names"]
    np.testing.assert_array_equal(scale, meta["scale"])
    np.testing.assert_array_equal(center, meta["center"])
    root = np.load(out / "metric.npz")["root"]
    ref = np.load(out / "seed.npz")
    start = np.load(out / "start.npz")
    dt, L = meta["dt"], meta["L"]
    chains = meta.get("chains", 2)
    f = make_force(score)
    if meta.get("secant_lowe"):
        from lowe_force import LowEForce
        low = LowEForce.read(data, names)

    def decode(z):
        q = z @ root.T
        x = center + scale * q
        dx = np.broadcast_to(scale, x.shape).copy()
        dlog = np.zeros_like(q)
        for i, name in enumerate(names):
            if i >= 6 and "min" not in spec[name]["prior"]:
                continue
            l, r = (
                (LOW[i], HIGH[i])
                if i < 6
                else (spec[name]["prior"]["min"], spec[name]["prior"]["max"])
            )
            u = (center[i] - l) / (r - l)
            s = scale[i] / ((r - l) * u * (1 - u))
            ratio = expit(np.log(u) - np.log1p(-u) + s * q[:, i])
            x[:, i] = l + (r - l) * ratio
            dx[:, i] = (r - l) * s * ratio * (1.0 - ratio)
            dlog[:, i] = (1.0 - 2.0 * ratio) * s
        return x, np.log(dx).sum(-1), dx, dlog

    errors = {}

    def check(field, expected, observed, eps=1.0e-7):
        errors[field] = max(errors.get(field, 0.0), float(np.max(np.abs(expected - observed))))
        np.testing.assert_allclose(expected, observed, rtol=0, atol=eps, err_msg=field)

    def evaluate(z, x, c, parts, ld, jac=None, g=None):
        xx, logj, dx, dlog = decode(z)
        check("x", xx, x, 1e-9)
        check("log_jacobian", logj, ld)
        grad = None
        if jac is None:
            s = np.asarray(score(xx, c))
        else:
            s, n, cp = map(np.asarray, f(xx, c))
            gg = n.copy()
            if meta.get("secant_lowe"):
                # Reconstruct the additional force with independent NumPy indexing.
                a = xx[:, low.calibration, None]
                w = low.factor/a**2
                u = c[:, 1, low.multipoles]*w
                k = np.floor(u).astype(int)
                lo = np.take_along_axis(low.table, np.maximum(0, k.T-1), axis=1).T
                hi = np.take_along_axis(low.table, np.minimum(low.table.shape[1]-1, k.T+1), axis=1).T
                gg[:, low.calibration] -= np.sum((hi-lo)*u/a, axis=1)
                cp = cp.copy()
                cp[:, 1, low.multipoles] += .5*(hi-lo)*w
            gg[:, :6] += np.einsum("dijk,ijk->id", jac, cp)
            check("scaled_force", gg * scale, g * scale)
            grad = (gg * dx + dlog) @ root
        check("likelihood", s, parts, 2e-6)
        return s.sum(-1) + logj, grad, s[:, 2]

    rows = []
    for label in ("hmc", "native", "rw"):
        if not any(r["label"] == label for r in meta["moves"]):
            continue
        key = jax.random.PRNGKey(meta["seed"] + int(label == "rw"))
        z = start["z"]
        if label in ("hmc", "native"):
            val, grad, low = evaluate(
                z, ref["x"], ref["c"], ref["parts"], ref["ld"], ref["jac"], ref["force"]
            )
            check("grad", grad, start["grad"])
            check("logp", val, start["logp"])
        else:
            a = np.load(out / "forward.npz")
            val, grad, low = evaluate(z, a["x"], a["c"], a["parts"], a["ld"])
        for i in range(sum(row["label"] == label for row in meta["moves"])):
            d = np.load(out / f"{label}_{i}.npz")
            key, pk, ak = jax.random.split(key, 3)
            keys = jax.random.split(ak, chains)
            np.testing.assert_array_equal(keys, d["keys"])
            np.testing.assert_array_equal(key, d["key"])
            p0 = np.array(
                [
                    jax.random.normal(k, (len(names),), dtype=jnp.float64)
                    for k in jax.random.split(pk, chains)
                ]
            )
            if label in ("hmc", "native"):
                check("momentum", p0, d["p0"])
                v, p, gg = z.copy(), p0.copy(), grad
                for j in range(L):
                    p += 0.5 * dt * gg
                    v += dt * p
                    get = lambda k: d[k + "_step" + str(j)]
                    trial, gg, triallow = evaluate(
                        v, get("x"), get("c"), get("parts"), get("ld"), get("jac"), get("force")
                    )
                    p += 0.5 * dt * gg
                check("momentum", p, d["p1"])
                check("grad", gg, d["proposal_force"])
                ratio = trial - val + 0.5 * np.sum(p0**2 - p**2, axis=1)
            else:
                v = z + meta["rw_scale"] * p0
                trial, _, triallow = evaluate(v, d["trial_x"], d["cube"], d["parts"], d["ld"])
                ratio = trial - val
            check("z", v, d["proposal"])
            check("logp", trial, d["tested"])
            check("log_acceptance", ratio, d["delta"])
            u = np.array([jax.random.uniform(k, (), dtype=jnp.float64) for k in keys])
            take = np.log(u) < ratio
            np.testing.assert_array_equal(take, d["accept"])
            check("accept_prob", np.exp(np.minimum(ratio, 0.0)), d["prob"])
            jump = triallow - low
            omit = np.log(u) < ratio - jump
            rows.append(
                dict(
                    label=label,
                    i=i,
                    taken=take.tolist(),
                    lowE_delta=jump.tolist(),
                    different_without_lowE=int((take != omit).sum()),
                    max_abs_probability_change=float(
                        np.max(abs(np.exp(np.minimum(ratio - jump, 0.0)) - d["prob"]))
                    ),
                )
            )
            z = np.where(take[:, None], v, z)
            val = np.where(take, trial, val)
            low = np.where(take, triallow, low)
            if label in ("hmc", "native"):
                grad = np.where(take[:, None], gg, grad)
                check("grad", grad, d["grad"])
            check("z", z, d["z"])
            check("x", decode(z)[0], d["x"])
            check("logp", val, d["logp"])
    report = dict(rows=rows, max_abs_deviation=errors)
    (report_path or out.parent / "replay.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("Replayed", len(rows) * chains, "decisions. Max errors", errors)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("forces"))
    p.add_argument("--report", type=Path)
    a = p.parse_args()
    run(a.out, a.data, a.report)
