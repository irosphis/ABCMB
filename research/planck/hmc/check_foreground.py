"""Test a Plik foreground transition at one fixed cosmology against importance sampling."""

import argparse
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np

from diagnostics import ess, stats
from foreground import FIXED, conditional, kernel
from target import build_target


def reference(mean, chol, lo, hi, batches=96):
    """Independent NumPy draws in linear template coordinates, including the Jacobian."""
    rng = np.random.default_rng(307110)
    root = np.linalg.inv(chol.T)
    accepted = []
    for _ in range(batches):
        u = mean+rng.normal(size=(16384, len(mean)))@root.T
        valid = (u[:, 0] > 0.) & (u[:, 2] > 0.)
        u = u[valid]
        u[:, 1] /= np.sqrt(u[:, 0]*u[:, 2])
        accepted.append(u[np.all((u > lo) & (u < hi), axis=1)])
    x = np.concatenate(accepted)
    w = 1./np.sqrt(x[:, 0]*x[:, 2])
    w /= w.sum()
    mu = w@x
    se = np.sqrt((w*w)@((x-mu)**2))
    sd = np.sqrt(w@((x-mu)**2))
    return mu, se, sd, dict(draws=16384*batches, in_support=len(x), ess=1./np.sum(w*w))


def test(data, seed, out, steps, candidates):
    spec = json.loads((Path(__file__).resolve().parents[1]/"nuisance.json").read_text())
    names, center, _, score, _ = build_target(data, spec)
    prepare, lo, hi, size = conditional(data, names, center, spec)
    step = kernel(prepare, lo, hi, score, candidates)
    m = 4
    with np.load(seed) as f:
        x, c = (jnp.asarray(np.repeat(f[k][:1], m, axis=0)) for k in ("x", "c"))
    parts = score(x, c)
    mean, chol = jax.device_get(prepare(x, c))
    mu, se, sd, importance = reference(mean[0], chol[0], np.asarray(lo), np.asarray(hi))
    print("Importance sampling", importance, flush=True)

    @jax.jit
    def update(key, x, c, parts):
        y, trial, take, delta, _, number, ok = step(jax.random.split(key, m), x, c, parts)
        # This simplifies only for the exact linear Gaussian model in this check.
        expected = .5*jnp.log((x[:, 9]*x[:, 11])/(y[:, 9]*y[:, 11]))
        next_x = jnp.where(take[:, None], y, x)
        next_parts = jnp.where(take[:, None], trial, parts)
        return next_x, next_parts, take, number, ok, jnp.abs(delta-expected)

    keys = jax.random.split(jax.random.PRNGKey(3244153), steps)
    samples, timings, decisions, counts, errors = [], [], [], [], []
    for i, key in enumerate(keys):
        before = time.perf_counter()
        x, parts, accept, n, ok, err = jax.block_until_ready(update(key, x, c, parts))
        timings.append(time.perf_counter()-before)
        if not np.all(ok):
            raise ArithmeticError("Invalid Plik conditional")
        samples.append(np.asarray(x[:, FIXED:]))
        decisions.append(np.asarray(accept))
        counts.append(np.asarray(n))
        errors.append(np.asarray(err))
        if i % 256 == 0:
            print(i, "acceptance", np.mean(decisions), "max discrepancy", np.max(errors), flush=True)
    if np.max(errors) > 1.e-8:
        raise ArithmeticError("Inconsistent Gaussian foreground ratios")
    draws = np.stack(samples[steps//4:])
    fields = {}
    for i, name in enumerate(names[FIXED:]):
        v = draws[..., i]
        rhat, bulk, tail = stats(v)
        mcse = v.std(ddof=1)/np.sqrt(ess(v.T.reshape(m*2, -1)))
        fields[name] = dict(mean=v.mean(), sd=v.std(ddof=1), mcse=mcse,
                            control_mean=mu[i], control_sd=sd[i], control_mcse=se[i],
                            standardized_difference=(v.mean()-mu[i])/np.hypot(mcse, se[i]),
                            rhat=rhat, ess_bulk=bulk, ess_tail=tail)
    report = dict(device=jax.devices()[0].device_kind, chains=m, steps=steps,
                  candidates=candidates, burn=steps//4, basis=size, importance=importance,
                  acceptance=float(np.mean(decisions)), max_logratio_error=float(np.max(errors)),
                  empty=int((np.asarray(counts) == 0).sum()), first_s=timings[0],
                  mean_warm_s=float(np.mean(timings[2:])), parameters=fields)
    out.write_text(json.dumps(report, allow_nan=False, indent=2)+"\n")
    print("Largest absolute standardized mean difference",
          max(abs(r["standardized_difference"]) for r in fields.values()), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--seed", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=2048)
    p.add_argument("--candidates", type=int, default=512)
    args = p.parse_args()
    if args.steps < 64 or args.steps % 16:
        p.error("Use a multiple of 16 with at least 64 steps")
    test(args.data, args.seed, args.out, args.steps, args.candidates)
