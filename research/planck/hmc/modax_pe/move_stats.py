"""Separate posterior motion from HMC and the subsequent conditional update."""

import numpy as np


def motion(raw, discard, keep, names, initial, root, pilot):
    """Mean squared physical jumps in units of one retained marginal variance."""
    names = list(names)
    pos = raw["x"]
    accepted = raw["accepted"]
    endpoint = raw["endpoint"]
    if (
        pos.ndim != 3
        or pos.shape != endpoint.shape
        or pos.shape[-1] != len(names)
        or pos.shape[1:] != initial.shape
        or accepted.shape != pos.shape[:2]
        or discard < 0
        or keep < 2
        or discard + keep > len(pos)
        or root.shape != pilot.shape
        or root.shape != (len(names), len(names))
    ):
        raise ValueError("Unexpected chain, metric or posterior range")
    previous = np.concatenate([initial[None], pos[:-1]], axis=0)
    mid = np.where(accepted[..., None], endpoint, previous)
    refresh = raw.get("fg_accept", np.zeros_like(accepted))
    if refresh.shape != accepted.shape:
        raise ValueError("Mismatched conditional decisions")
    # The HMC endpoint and retained points have separately evaluated
    # coordinate maps on the GPU. Permit FP64 rounding in those maps.
    np.testing.assert_allclose(mid[~refresh], pos[~refresh], atol=1e-10, rtol=1e-12)
    np.testing.assert_allclose(mid[..., :9], pos[..., :9], atol=1e-10, rtol=1e-12)
    at = slice(discard, discard + keep)
    std = pos[at].std(axis=(0, 1), ddof=1)
    if not np.all(np.isfinite(std) & (std > 0)) or np.any(np.linalg.norm(pilot, axis=1) == 0):
        raise ValueError("A fixed parameter cannot normalize a jump")
    a = (mid[at] - previous[at]) / std
    b = (pos[at] - mid[at]) / std

    def mean(t):
        return np.mean(t, axis=(0, 1))

    terms = dict(
        hmc=mean(a * a),
        foreground=mean(b * b),
        cross=2 * mean(a * b),
        total=mean((a + b) ** 2),
        relative_metric_width=np.linalg.norm(root, axis=1) / np.linalg.norm(pilot, axis=1),
    )
    np.testing.assert_allclose(
        terms["hmc"] + terms["foreground"] + terms["cross"], terms["total"], atol=5e-13, rtol=1e-12
    )
    return dict(
        retained_proposals=int(accepted[at].size),
        accepted_hmc=int(accepted[at].sum()),
        conditional_moves=int(refresh[at].sum()),
        conditional_after_rejection=int((refresh[at] & ~accepted[at]).sum()),
        coordinates={
            k: {name: float(v[i]) for name, v in terms.items()} for i, k in enumerate(names)
        },
    )


def analyze(path, raw, summary):
    with np.load(path / "metric.npz", allow_pickle=False) as m:
        return motion(
            raw,
            summary["discarded_per_chain"],
            summary["kept_per_chain"],
            summary["names"],
            m["x"],
            m["root"],
            m["pilot_root"],
        )
