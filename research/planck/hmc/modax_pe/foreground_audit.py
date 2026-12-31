"""Post-process the linear Plik point-source conditional using the saved proposal pools.

This diagnostic does not change an acceptance probability or generate a posterior chain.
Use with the exact replayed Plik design, physical keys and recorded proposal count.
"""

from pathlib import Path
import argparse
import json
import numpy as np
from scipy.stats import truncnorm
import jax
import jax.numpy as jnp
from foreground import conditional, refresh_keys
from .multiple_try import pick_uniform
from .foreground_pool import average

pool_mean = jax.jit(average)

PS = ("ps_A_100_100", "ps_A_143_143", "ps_A_143_217", "ps_A_217_217")
ACTIVE = np.r_[0:4, 8:12]
FREE = np.setdiff1d(np.arange(18), ACTIVE)
SELECTED = np.r_[1, 3:18]


def linear(x):
    y = x[:, 9:].copy()
    y[:, 1] *= np.sqrt(y[:, 0] * y[:, 2])
    return y


def linear_candidates(seed, chains):
    def normals(k):
        return jax.random.normal(jax.random.split(k, 2)[0], (18, 512), dtype=jnp.float64)

    def one(i):
        keys = refresh_keys(seed, i, chains)
        return jax.vmap(normals)(keys), jax.vmap(pick_uniform)(keys)

    return jax.jit(jax.vmap(one))


def assemble(folder):
    report = json.loads((folder / "summary.json").read_text())
    s = report.get("config", report)
    multi = bool(s.get("multiple_try"))
    if s["foreground"] != 512 or tuple(s["names"][17:21]) != PS:
        raise ValueError("Unexpected foreground names or count")
    rows = []
    for path in sorted(folder.glob("block_*.npz")):
        with np.load(path, allow_pickle=False) as d:
            row = {k: d[k] for k in ("x", "fg_y", "fg_count", "fg_ratio", "fg_delta", "fg_accept")}
            if multi:
                row.update(
                    main=d["accepted"], proposal=d["trial"][:, -1], mass=d["fg_pool"][..., 0]
                )
            else:
                row.update(main=d["accept"], proposal=d["y"], mass=np.zeros_like(d["fg_delta"]))
            rows.append(row)
    t = {k: np.concatenate([v[k] for v in rows]) for k in rows[0]}
    n = len(t["x"])
    if n != report["completed"] or n % 4:
        raise ValueError("A complete prefix is required")
    burn = n // 4
    previous = t["x"][burn - 1 : -1]
    t = {k: v[burn:] for k, v in t.items()}
    t["old"] = np.where(t["main"][..., None], t["proposal"], previous)
    np.testing.assert_allclose(
        t["x"], np.where(t["fg_accept"][..., None], t["fg_y"], t["old"]), atol=2e-10, rtol=2e-12
    )
    return s, t, burn


def chosen(chol, z, noise, ratio, nonempty):
    """The log Gaussian density change fixes the noise projection for the recorded slot."""
    w = np.einsum("ni,nij->nj", z, chol)
    target = ratio + 0.5 * np.sum(w * w, axis=-1)
    error = np.abs(np.einsum("ni,nij->nj", w, noise) - target[:, None])
    err, alt = np.partition(error, 1, axis=1)[:, :2].T[:, nonempty]
    if np.any(err > 1e-8) or np.any(alt < 1e-7):
        raise ArithmeticError(f"Non-unique foreground match: {err.max()} {alt.min()}")
    return error.argmin(axis=1), err, alt


def recover(chol, d, noise, pick, lo, hi, multi):
    old = linear(d["old"])
    y = linear(d["fg_y"])
    n = d["fg_count"]
    ok = n > 0
    slot, err, second = chosen(chol, y - old, noise, d["fg_ratio"] - d["fg_delta"], ok)
    rows = np.arange(len(y))
    all_u = np.linalg.solve(chol.transpose(0, 2, 1), noise)
    mean = y - all_u[rows, :, slot]
    u = mean[:, :, None] + all_u
    scale = np.sqrt(np.maximum(u[:, 0] * u[:, 2], 0.0))
    u[:, 1] /= np.where(scale > 0, scale, 1.0)
    valid = ((u > lo[None, :, None]) & (u < hi[None, :, None])).all(axis=1)
    np.testing.assert_array_equal(valid.sum(1)[ok], n[ok])
    if multi:
        p = np.where(valid, 1 / np.where(valid, scale, 1.0), 0.0)
        weights = p.cumsum(1)
        selected = np.argmax(valid & (weights > pick[:, None] * weights[:, -1:]), axis=1)
        rest = weights[:, -1] - p[rows, slot]
        np.testing.assert_allclose(rest[ok], d["mass"][ok], atol=1e-9, rtol=1e-10)
    else:
        selected = valid.argmax(1)
    np.testing.assert_array_equal(slot[ok], selected[ok])
    valid[~ok] = False
    pooled = np.asarray(pool_mean(d["old"][:, 9:], u.transpose(0, 2, 1), valid))
    return mean, err, second, pooled


def means(chol, mean, x):
    """Integrate ten Gaussian nuisance amplitudes, then condition one bounded amplitude at a time."""
    eye = np.eye(18)[:, ACTIVE]
    projected = np.linalg.solve(chol, np.broadcast_to(eye, (len(chol), *eye.shape)))
    precision = np.linalg.inv(projected.transpose(0, 2, 1) @ projected)
    u = linear(x)
    diff = u[:, ACTIVE] - mean[:, ACTIVE]
    score = np.einsum("nij,nj->ni", precision, diff)
    # For the ten free amplitudes use the ordinary conditional Gaussian mean.
    result = mean.copy()
    cov = np.linalg.solve(chol.transpose(0, 2, 1), projected)
    result[:, FREE] += np.einsum("nij,nj->ni", cov[:, FREE], score)
    # For six bounded coordinates all other hard limits are constant.
    # Integrate out the ten unconstrained amplitudes before truncating.
    slots = np.r_[1, 3:8]
    sd2 = 1 / np.diagonal(precision, axis1=1, axis2=2)[:, slots]
    mu = u[:, ACTIVE[slots]] - sd2 * score[:, slots]
    sigma = np.sqrt(sd2)
    top = np.full_like(mu, 400.0)
    top[:, 0] = np.sqrt(u[:, 0] * u[:, 2])
    top[:, 1] = 10.0
    tn = mu + sigma * truncnorm.mean(-mu / sigma, (top - mu) / sigma)
    if not np.all((tn >= 0) & (tn <= top)):
        raise ArithmeticError("Truncation fell outside the physical range")
    tn[:, 0] /= top[:, 0]
    result[:, ACTIVE[slots]] = tn
    return result[:, SELECTED]


def audit(folder, data, spec):
    s, t, burn = assemble(folder)
    chains = s["chains"]
    multi = bool(s.get("multiple_try"))
    prepare, lo, hi, _ = conditional(data, s["names"], np.array(s["center"]), spec)
    lo, hi = np.asarray(lo), np.asarray(hi)
    np.testing.assert_array_equal(np.where(np.isfinite(lo))[0], ACTIVE)
    np.testing.assert_array_equal(lo[ACTIVE], np.zeros(8))
    np.testing.assert_array_equal(hi[ACTIVE], [200, 1, 10, 10, 400, 400, 400, 400])
    randoms = linear_candidates(s["seed"], chains)

    @jax.jit
    def factors(x):
        return prepare(x, jnp.zeros((len(x), 4, 2509), dtype=jnp.float64))[1]

    checks = []
    measure = []
    out = []
    empty = 0
    pooled = []
    step = 128 // chains
    n = len(t["x"])
    for i in range(0, n, step):
        rounds = np.arange(burn + i, min(burn + i + step, burn + n))
        d = {k: v[i : i + len(rounds)].reshape((-1,) + v.shape[2:]) for k, v in t.items()}
        noise, u = jax.device_get(randoms(jnp.asarray(rounds, dtype=jnp.int32)))
        chol = np.asarray(factors(d["x"]))
        mean, err, alt, mix = recover(chol, d, noise.reshape(-1, 18, 512), u.ravel(), lo, hi, multi)
        ok = d["fg_count"] > 0
        empty += int(sum(~ok))
        ps = d["x"][:, SELECTED + 9]
        rb = ps.copy()
        rb[ok] = means(chol[ok], mean[ok], d["x"][ok])
        pooled.append(mix)
        out.append(rb)
        if err.size:
            measure.append([err.max(), alt.min()])
        for j, itr in enumerate(rounds):
            if multi and itr % 8 == 0:
                with np.load(folder / f"sky_{itr // 8:04d}.npz") as a:
                    c = a["c"][-1]
            elif not multi and (folder / f"spectra_{itr:06d}.npz").is_file():
                with np.load(folder / f"spectra_{itr:06d}.npz") as a:
                    c = a["retained"]
            else:
                continue
            sl = slice(chains * j, chains * (j + 1))
            truth, L = map(np.asarray, prepare(d["x"][sl], c))
            valid = ok[sl]
            np.testing.assert_allclose(L, chol[sl], atol=2e-10, rtol=1e-10)
            checks.extend(abs(truth - mean[sl])[valid].max(1))
    if not checks or max(checks) > 1e-6:
        raise ArithmeticError("Independent spectra failed to reproduce the conditional means")
    conditional_means = np.concatenate(out).reshape(n, chains, len(SELECTED))
    pool_estimate = np.concatenate(pooled).reshape(n, chains, 18)
    meta = dict(
        names=s["names"][9:],
        columns=SELECTED.tolist(),
        seed=int(s["seed"]),
        multiple_try=multi,
        burn=burn,
        chains=chains,
        draws=n * chains,
        empty=empty,
        valid_candidates=int(t["fg_count"].sum()),
        sky_count=len(checks),
        max_sky_error=float(max(checks)),
        max_error=float(np.max(measure, axis=0)[0]),
        min_runner_up=float(np.min(measure, axis=0)[1]),
    )
    return dict(raw=t["x"][..., 9:], conditional=conditional_means, pool=pool_estimate), meta


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path, help="Directory containing the full Planck 2018 baseline")
    p.add_argument("out", type=Path)
    p.add_argument("--frame", type=Path, required=True)
    p.add_argument("--combined", type=Path, required=True)
    p.add_argument("--primary", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True)
    args = p.parse_args()
    if jax.default_backend() != "cpu" or not jax.config.x64_enabled:
        raise ValueError("Use the CPU x64 JAX analysis environment")
    spec = json.loads((Path(__file__).parents[2] / "nuisance.json").read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    for name in ["frame", "reference", "combined", "primary"]:
        arrays, meta = audit(getattr(args, name), args.data, spec)
        np.savez_compressed(args.out / (name + ".npz"), **arrays)
        (args.out / (name + ".json")).write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
        print(
            name, meta["draws"], meta["empty"], meta["sky_count"], meta["max_sky_error"], flush=True
        )
