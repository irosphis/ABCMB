"""Matched proposals for the amplitude shear, with a separate direct endpoint audit."""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from dynamics import amplitude_coordinates, coordinates
from endpoint import Endpoint, timed
from lowe_force import LowEForce
from reference.samples import gpu
from run_tangent import HERE, recover, save
from tangent import dynamics
from target import build_target


def select(x, size):
    rng = np.random.default_rng(145512)
    tau = x[:, 3]
    masks = [tau < .039, (.048 < tau) & (tau < .059), tau > .070]
    groups = [rng.choice(np.flatnonzero(m), size) for m in masks]
    return np.array([*groups, rng.choice(len(x), size)]).T


def summarize(y, x, log_ratio, scale):
    a = np.exp(np.minimum(log_ratio, 0.))
    jump = ((y-x)/scale)**2*a[..., None]
    return dict(probability=a.mean(0).tolist(), tau=jump[:, :, 3].mean(0).tolist(),
                log_amplitude=jump[:, :, 4].mean(0).tolist())


def generate(folder, out, spec, names, center, scale, score, data, size):
    # Use the unmodified reference pilot metric in both coordinate systems.
    # The endpoint scores here are local diagnostics only.
    x, _ = gpu(folder)
    if len(x) < 512:
        raise ValueError("Use at least 512 saved rounds")
    x = x[:512].reshape(-1, len(names))
    ids = select(x, size)
    plain = coordinates(names, center, scale, spec)
    local, root = recover(folder/"anchor.npz")
    low = LowEForce.read(data, names)
    result = {"x": x[ids], "ids": ids, "scale": scale}
    for method in ("logit", "amplitude"):
        coupled = method == "amplitude"
        encode, decode = amplitude_coordinates(*plain, center, scale) if coupled else plain
        grad, proposal = dynamics(decode, score, low, 5, coupled=coupled)
        z = np.linalg.solve(np.asarray(root), encode(x).T).T
        np.testing.assert_allclose(decode(jnp.asarray(z)@root.T)[0], x, atol=1.e-12, rtol=0.)
        records = []
        for j, idx in enumerate(ids):
            q = jnp.asarray(z[idx])
            g, ok = grad(q, root, local)
            _, _, start, end, y, ld, bad = proposal(
                jax.random.PRNGKey(338114+j), q, jnp.zeros(len(idx)), g, root, local, .285)
            if not np.all(ok) or np.any(bad):
                raise ArithmeticError("Unexpected fallback")
            v, base_ld = decode(q@root.T)[:2]
            kinetic = .5*(start.momentum**2-end.momentum**2).sum(-1)
            extra = ld-base_ld+kinetic
            p = score(v, local.spectra(v))
            p1 = score(y, local.spectra(y))
            records.append(jax.device_get((y, extra, extra+(p1-p).sum(-1), start.momentum)))
        y, add, delta, momentum = map(np.stack, zip(*records))
        if coupled:
            np.testing.assert_array_equal(result["momentum"], momentum)
        result.update({method: y, method+"_add": add, method+"_local": delta, "momentum": momentum})
        print(method, "local only", summarize(y, x[ids], delta, scale), flush=True)
    save(out, **result)


def direct(source, out, center, scale, score):
    if jax.default_backend() != "gpu":
        raise ValueError("Direct ABCMB evaluation requires CUDA")
    with np.load(source) as d:
        rows = dict(d)
    np.testing.assert_array_equal(rows["scale"], scale)
    initial = jnp.asarray(center[:6]+np.array([[-.5], [.5]])*scale[:6])
    model, setup = timed(Endpoint, initial, 512)
    print("Model setup", setup, flush=True)
    count = len(rows["x"])
    scores, times, trials = [], [], []
    for i in range(count):
        # Always solve all three sky sets under one numerical convention.
        block = []
        for key in ("x", "logit", "amplitude"):
            v = jnp.asarray(rows[key][i])
            c, _, stats, timing = model.compute(v[:, :6], False)
            block.append(np.asarray(score(v, c)))
            times.append(timing)
            trials.append(stats)
        scores.append(np.stack(block))
        if (i+1) % 8 == 0 or i+1 == count:
            save(out, parts=np.stack(scores), timings=np.stack(times), trials=np.stack(trials),
                 setup_s=np.asarray(setup))
            print(i+1, "of", count, flush=True)


def report(source, results, scale):
    with np.load(source) as f, np.load(results) as r:
        parts = r["parts"]
        if parts.shape != (len(f["x"]), 3, 4, 4):
            raise ValueError("Incomplete direct run")
        stats = dict(size=len(parts), unique=[len(np.unique(x)) for x in f["ids"].T],
                     groups=["tau < .039", ".048 < tau < .059", "tau > .070", "uniform rows"])
        paired = []
        if not np.isfinite(parts).all():
            raise ValueError("Nonfinite endpoint evaluation")
        for i, method in enumerate(("logit", "amplitude"), 1):
            delta = (parts[:, i]-parts[:, 0]).sum(-1)+f[method+"_add"]
            stats[method] = {k: summarize(f[method], f["x"], d, scale)
                             for k, d in (("local", f[method+"_local"]), ("direct", delta))}
            probability = np.exp(np.minimum(delta, 0.))
            jump = probability[..., None]*((f[method]-f["x"])/scale)**2
            paired.append(np.stack((probability, jump[..., 3], jump[..., 4])))
        stats["paired"] = {}
        for key, diff in zip(("probability", "tau", "log_amplitude"),
                             paired[1]-paired[0], strict=True):
            change = stats["paired"][key] = dict(
                mean=diff.mean(0).tolist(), median=np.median(diff, axis=0).tolist(),
                positive=(diff > 0.).sum(0).tolist())
            if len(parts) > 1:
                change["conditional_se"] = (diff.std(0, ddof=1)/np.sqrt(len(parts))).tolist()
        return stats


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("prepare", "direct", "report"))
    p.add_argument("source", type=Path, help="Pilot chain folder or prepared proposals")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--data", type=Path)
    p.add_argument("--results", type=Path)
    p.add_argument("--size", type=int, default=64)
    args = p.parse_args()
    if not jax.config.x64_enabled or args.size < 1:
        p.error("Use FP64 and a positive number of proposals per group")
    if args.mode == "report":
        if not args.results:
            p.error("Pass --results with the direct endpoints")
        from target import COSMO_SCALE
        with np.load(args.source) as src:
            widths = src["scale"]
        np.testing.assert_array_equal(widths[:6], COSMO_SCALE)
        rows = report(args.source, args.results, widths)
        args.out.write_text(json.dumps(rows, indent=2, allow_nan=False)+"\n")
    else:
        if not args.data:
            p.error("Pass --data with the Planck directory")
        spec = json.loads((HERE.parent/"nuisance.json").read_text())
        names, center, scale, score, _ = build_target(args.data, spec)
        if args.mode == "prepare":
            generate(args.source, args.out, spec, names, center, scale, score, args.data, args.size)
        else:
            direct(args.source, args.out, center, scale, score)
