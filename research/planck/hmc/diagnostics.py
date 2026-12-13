"""Offline diagnostics of conditional, not cosmological, chains. NumPy only."""

import json
from pathlib import Path
from statistics import NormalDist

import numpy as np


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


def summarize(path):
    data = np.load(path)
    x = data["x"]
    n = len(x)
    burn = n // 4
    x = x[burn:]
    assert np.isfinite(x).all()
    names = data["names"].tolist()
    diag = np.asarray([stats(x[:, :, i]) for i in range(x.shape[-1])])
    wall = float(data["times"].sum())
    den = float(data["times"][len(data["times"]) // 4 :].sum())
    return dict(
        names=names,
        chains=x.shape[1],
        total_per_chain=n,
        burn=burn,
        all_block_seconds=wall,
        retained_seconds=den,
        shared_setup=float(data["setup"]),
        first_block=float(data["times"][0]),
        mean_accept=float(data["accepted"][burn:].mean()),
        mean_probability=float(data["prob"][burn:].mean()),
        divergences=int((data["delta"][burn:] < -1000).sum()),
        rhat_max=float(diag[:, 0].max()),
        worst=names[diag[:, 0].argmax()],
        min_bulk=float(diag[:, 1].min()),
        median_bulk=float(np.median(diag[:, 1])),
        median_ess_per_s=float(np.median(diag[:, 1]) / den),
        min_ess_per_s=float(diag[:, 1].min() / den),
        min_tail=float(diag[:, 2].min()),
        rhat=diag[:, 0].tolist(),
        bulk_ess=diag[:, 1].tolist(),
        tail_ess=diag[:, 2].tolist(),
        mean=x.mean(axis=(0, 1)).tolist(),
        std=x.std(axis=(0, 1)).tolist(),
    )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=Path("conditional"))
    folder = p.parse_args().folder
    out = {}
    for name in ["rw", "hmc"]:
        d = summarize(folder / f"{name}.npz")
        assert d["total_per_chain"] == 4096
        print(
            name,
            {
                k: round(v, 4) if isinstance(v, float) else v
                for k, v in d.items()
                if not isinstance(v, list)
            },
        )
        out[name] = d
    (folder / "diagnostics.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
