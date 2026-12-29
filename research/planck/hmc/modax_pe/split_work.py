"""Measure the Gaussian residual force and account for the accepted energy test.

The state before a trajectory includes any previous conditional update.
The proposed state is evaluated before the new conditional update. Mixing
these two stages would assign unrelated foreground changes to the orbit.
"""

import argparse
import json
from pathlib import Path

import numpy as np


BLOCKS = {"cosmology": slice(6), "calibration": slice(6, 9), "foreground": slice(9, 27)}


def decompose(origin, z, lp, block, *, separate):
    """Return full queried corrections and net oscillator work per coordinate."""
    q = block["position"]
    start = np.concatenate([z[None], block["z"][:-1]])
    previous = np.concatenate([lp[None], block["logp"][:-1]])
    if (
        q.ndim != 4
        or q.shape[1] < 2
        or q.shape[2:] != origin.shape
        or origin.shape[-1] != 27
        or block["force"].shape != q.shape
        or start.shape != q[:, -1].shape
        or previous.shape != start.shape[:2]
    ):
        raise ValueError("Expected full split histories including all trial states")
    if separate:
        np.testing.assert_array_equal(
            q[..., 9:], np.broadcast_to(start[:, None, :, 9:], q[..., 9:].shape)
        )
        np.testing.assert_array_equal(block["p1"][..., 9:], block["p0"][..., 9:])
    residual = block["force"][:, :-1] + (q[:, :-1] - origin)
    position_change = ((q[:, -1] - origin) ** 2 - (start - origin) ** 2) / 2
    work = position_change + (block["p1"] ** 2 - block["p0"] ** 2) / 2
    trial = block["parts"][:, -1].sum(-1) + block["ld"][:, -1]
    correction = trial - previous + position_change.sum(-1)
    mismatch = correction - work.sum(-1) - block["delta"]
    if not all(np.isfinite(x).all() for x in (residual, work, correction, mismatch)):
        raise ValueError("Nonfinite energy or force")
    np.testing.assert_allclose(mismatch, 0, rtol=0, atol=5.0e-9)
    return residual, work, mismatch


def profile(folder, report, discard, keep):
    """Use all trials in the retained interval, including rejected ones."""
    if report.get("integrator") != "split" or discard < 0 or keep <= 0:
        raise ValueError("Supply a split trajectory and a nonempty range")
    with np.load(folder / "metric.npz", allow_pickle=False) as initial:
        origin = initial["origin"]
    with np.load(folder / "initial.npz", allow_pickle=False) as initial:
        z, lp = initial["z"], initial["value"]
    separate = bool(report.get("separate_foreground"))
    rows = []
    total = 0
    for i in range(report["blocks"]):
        with np.load(folder / f"block_{i:04d}.npz", allow_pickle=False) as data:
            r, w, e = decompose(origin, z, lp, data, separate=separate)
            z, lp = data["z"][-1], data["logp"][-1]
            left, right = max(discard - total, 0), min(discard + keep - total, len(w))
            if right > left:
                rows.append((r[left:right], w[left:right], e[left:right]))
            total += len(w)
    if total != report["completed"] or discard + keep > total:
        raise ValueError("Incomplete trajectory")
    residual, work, error = [np.concatenate(v) for v in zip(*rows, strict=True)]
    # The correction is an additive impulse on a momentum, before multiplying
    # by dt. Inactive dimensions still have a recorded score but no impulse.
    squared = np.mean(residual**2, axis=(0, 1, 2))
    summary = {}
    for label, sl in BLOCKS.items():
        active = label != "foreground" or not separate
        net = work[..., sl].sum(-1)
        summary[label] = dict(
            hmc_active=active,
            mean_squared_residual_norm=float(squared[sl].sum()),
            fraction=float(squared[sl].sum() / squared.sum()) if squared.sum() else None,
            net_work_rms=float(np.mean(net**2) ** 0.5),
            net_work_abs_p95=float(np.quantile(np.abs(net), 0.95)),
        )
    return dict(
        proposals=int(error.size),
        force_queries=int(residual.size // 27),
        maximum_energy_mismatch=float(np.max(np.abs(error))),
        mean_squared_residual_per_coordinate=squared.tolist(),
        blocks=summary,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("analysis", type=Path)
    args = parser.parse_args()
    report = json.loads((args.folder / "summary.json").read_text())
    stats = json.loads((args.analysis / "direct.json").read_text())
    result = profile(args.folder, report, stats["discarded_per_chain"], stats["kept_per_chain"])
    (args.analysis / "split-work.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
