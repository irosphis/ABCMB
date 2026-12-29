"""Find the first disagreement between matching forward and reverse physical kicks."""

import argparse
import json
from pathlib import Path

import numpy as np


def diagnose(folder):
    meta = json.loads((folder / "summary.json").read_text())
    if meta.get("integrator") != "split" or "reverse" not in meta:
        raise ValueError("Use a split run with a fresh reverse block")
    last = meta["blocks"] - 1
    with np.load(folder / f"block_{last:04d}.npz", allow_pickle=False) as src:
        f = dict(src)
    with np.load(folder / "reverse.npz", allow_pickle=False) as src:
        b = dict(src)
    with np.load(folder / "metric.npz", allow_pickle=False) as src:
        origin = src["origin"]
    start = "initial.npz" if last == 0 else f"block_{last - 1:04d}.npz"
    with np.load(folder / start, allow_pickle=False) as src:
        prev = src["z"] if last == 0 else src["z"][-1]
        parts = src["parts"] if last == 0 else src["retained"][-1]
    entry = np.concatenate((prev[None], f["z"][:-1]))
    initial_parts = np.concatenate((parts[None], f["retained"][:-1]))
    # This algebraic replay holds the recorded force values fixed. It
    # isolates rotation and shear rounding without rerunning the physics.
    z, p = f["position"][:, -1], -f["p1"]
    count = meta.get("inner_steps", 1)
    dt, n = meta["dt"] / count, meta["steps"] * count

    active = meta.get("separate_foreground", False)
    mask = np.arange(z.shape[-1]) < (9 if active else z.shape[-1])

    kick_mask = mask & (np.arange(z.shape[-1]) >= (3 if meta.get("tau_kick") else 0))

    def rotate(q, v, boundary):
        angle = np.where(np.arange(q.shape[-1]) < 6, meta["dt"] / 2 if boundary else 0.0, dt / 2)
        angle = np.where(mask, angle, 0.0)
        co, si = np.cos(angle), np.sin(angle)
        a = origin + co * (q - origin) + si * v
        return np.where(angle != 0, a, q), co * v - si * (q - origin)

    def cell_mismatch(a, c):
        return int(np.any(np.rint(a * 2**24) != np.rint(c * 2**24), axis=-1).sum())

    def maxima(x):
        return float(np.max(np.abs(x)))

    rows = []
    for r in range(n):
        j = n - 1 - r
        left, right = f["position"][:, j], b["position"][:, r]
        g = f["force"][:, j]
        gf = np.max(np.abs(g - b["force"][:, r]), axis=-1)
        phys = np.abs(f["trial"][:, j, :, :6] - b["trial"][:, r, :, :6])
        low = f["parts"][:, j, :, 2] - b["parts"][:, r, :, 2]
        z, p = rotate(z, p, r % count == 0)
        different = gf > 1e-10
        rows.append(
            dict(
                reverse_kick=r + 1,
                max_position=maxima(left - right),
                max_force=maxima(gf),
                changed_forces=int(different.sum()),
                changed_force_with_equal_cosmology=int((different & (phys.max(-1) == 0)).sum()),
                max_cosmology_change_at_changed_force=float(phys[different].max(initial=0)),
                changed_physical_coordinates=(phys[different] != 0).sum(0).tolist(),
                grid_disagreements=cell_mismatch(left, right),
                lowE_mismatches=int(np.sum(abs(low) > 1e-9)),
                fixed_force_replay_max_position=maxima(z - left),
                fixed_force_replay_grid_disagreements=cell_mismatch(z, left),
            )
        )
        z, p = rotate(z, np.where(kick_mask, p + dt * (g + z - origin), p), (r + 1) % count == 0)
    delta = np.max(abs(b["position"][:, -1] - entry), axis=-1)
    return dict(
        paths=int(delta.size),
        scale=meta.get("kick_scale"),
        force_threshold=1e-10,
        kicks=rows,
        max_position=maxima(delta),
        max_momentum=maxima(b["p1"] + f["p0"]),
        median_position=float(np.median(delta)),
        over_1e_minus_8=int(np.sum(delta > 1e-8)),
        lowE_endpoint_mismatches=int(
            np.sum(abs(b["parts"][:, -1, :, 2] - initial_parts[:, :, 2]) > 1e-9)
        ),
        max_log_ratio=maxima(b["delta"] + f["delta"]),
        fixed_force_replay_max_position=maxima(z - entry),
        fixed_force_replay_max_momentum=maxima(p + f["p0"]),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(diagnose(args.folder), indent=2, allow_nan=False) + "\n")
