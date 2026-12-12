"""Offline diagnostics of conditional, not cosmological, chains. NumPy only."""

import json
from pathlib import Path
from statistics import NormalDist

import numpy as np

folder = Path("fast")
skip = 1024


def rank_z(x):
    _, idx, counts = np.unique(x, return_inverse=True, return_counts=True)
    r = counts.cumsum() - (counts - 1) / 2
    nd = NormalDist()
    scores = np.array([nd.inv_cdf(p) for p in (r - 3 / 8) / (x.size + 1 / 4)])
    return scores[idx].reshape(x.shape)


def rh(x):
    m, n = x.shape
    within = np.mean(x.var(1, ddof=1))
    between = x.mean(1).var(ddof=1)
    return np.sqrt(1 - 1 / n + between / within)


def ess(x):
    # Split chains, biased autocovariances, Geyer's initial positive monotone pairs.
    m, n = x.shape
    within = np.mean(x.var(1, ddof=1))
    total = (n - 1) / n * within + x.mean(1).var(ddof=1)
    centered = x - x.mean(1, keepdims=True)
    s = np.fft.rfft(centered, n=2 * n, axis=1)
    ac = np.fft.irfft(s * s.conj(), axis=1)[:, :n].mean(0) / n
    rho = 1 - (within - ac) / total
    rho[0] = 1
    pairs = rho.reshape(-1, 2).sum(1)
    assert np.isfinite(pairs).all()
    stop = int(np.flatnonzero(np.r_[pairs <= 0, True])[0])
    tau = -1 + 2 * np.minimum.accumulate(pairs[:stop]).sum()
    return m * n / max(1 / np.log10(m * n), tau)


def stats(x):
    # Vehtari et al. (2021). Equal length splits, Blom scores and folded ranks.
    s = x.T.reshape(2 * x.shape[1], -1)
    z = rank_z(s)
    f = rank_z(np.abs(s - np.median(s)))
    q = np.quantile(s, [0.05, 0.95])
    return max(rh(z), rh(f)), ess(z), min(ess(s <= q[0]), ess(s >= q[1]))


def main():
    out = {"burn": skip, "seed": 20261212, "variants": {}}
    with np.load(folder / "proposal.npz") as maps:
        names = maps["names"].tolist()
        F = maps["F"]
        out["nuisance_order"] = names
        np.testing.assert_allclose(np.trace(maps["rescaled"].T @ F @ maps["rescaled"]), 2.38**2)
        np.testing.assert_allclose(np.trace(maps["correlated"].T @ F @ maps["correlated"]), 2.38**2)
        for method in ("original", "rescaled", "correlated"):
            with np.load(folder / f"{method}.npz") as z:
                x, a, inside, logp = map(z.__getitem__, ("x", "accepted", "inside", "logp"))
            assert x.shape == (4096, 4, 21) and not (a & ~inside).any()
            assert np.isfinite(x).all() and np.isfinite(logp).all()
            moves = np.diff(x, axis=0)
            np.testing.assert_array_equal(np.any(moves != 0, axis=2), a[1:])
            dx = moves[skip - 1 :]
            esjd = np.sum((dx @ F) * dx, axis=-1)
            x = x[skip:]
            rhat, bulk, tail = np.array([stats(v) for v in np.moveaxis(x, -1, 0)]).T
            result = dict(
                chains=x.shape[1],
                iterations_per_chain=len(x),
                accept=a[skip:].mean(),
                accept_by_chain=a[skip:].mean(0).tolist(),
                outside_prior=1 - inside[skip:].mean(),
                proposed_sq_metric_distance=np.trace(maps[method].T @ F @ maps[method]),
                esjd=esjd.mean(),
                esjd_by_chain=esjd.mean(0).tolist(),
                rhat_max=rhat.max(),
                worst_rhat=names[rhat.argmax()],
                ess_min=bulk.min(),
                ess_median=np.median(bulk),
                tail_min=tail.min(),
                rhat=rhat.tolist(),
                bulk_ess=bulk.tolist(),
                tail_ess=tail.tolist(),
            )
            out["variants"][method] = result
            print(method, {k: v for k, v in result.items() if not isinstance(v, list)})
    (folder / "diagnostics.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
