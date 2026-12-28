"""Measure first-hit quantization in ABCMB. No continuous switches enter sampling."""

import argparse
import json
from pathlib import Path

import numpy as np

GRID = np.linspace(-10.0, 0.0, 5000)
STEP = GRID[1] - GRID[0]
K_TAU = 240.0
MEAN_FREE_PATH = 5.0


def interpolate(fields, t, rate):
    """Match the Hermite interpolation of the tabulated reader, including its derivative."""
    u, slopes = fields
    i = np.clip(np.floor((t + 20.0) * rate).astype(int), 0, u.shape[1] - 2)
    b = np.arange(u.shape[0])[:, None]
    a = u[b, i]
    c = u[b, i + 1]
    lo = slopes[b, i]
    hi = slopes[b, i + 1]
    s = ((t - (i / rate - 20.0)) * rate)[..., None, None]
    h = s * s * (3.0 - 2.0 * s)
    z = a * (1.0 - h) + c * h + s * (1.0 - s) * ((1.0 - s) * lo - s * hi) / rate
    dt = (c - a) * (6.0 * s * (1.0 - s) * rate)
    dt += lo * (1.0 - 4.0 * s + 3.0 * s**2) + hi * (3.0 * s**2 - 2.0 * s)
    return z, dt


def residual(z, waves):
    """Each trigger must be positive. u2/u3 = (g/tau)/(g/tau_c) = tau_c/tau."""
    if np.any(z[..., 0, 2] <= 0.0):
        raise ValueError("Opacity must be positive in this diagnostic")
    return np.stack(
        (z[..., 0, 0] * waves / K_TAU - 1.0, z[..., 0, 1] / (MEAN_FREE_PATH * z[..., 0, 2]) - 1.0),
        -1,
    )


def analyze(table, waves, cut, saves, rate=512):
    """Find nearby simultaneous crossings for a diagnostic only.

    The stored ABCMB switch is always the authority. A mismatched bin
    signals that the tabulated coefficients cannot bracket this input.
    Do not silently use the diagnostic in that case.
    """
    col, batch, _, _ = table.shape
    if cut.shape != (col, batch, len(waves)) or np.any(cut[1:] != 0.0):
        raise ValueError("Expected first-hit ABCMB switches with zero tangents")
    q = table[..., [0, 2, 3]]
    slopes = (
        -q[..., :-6, :]
        + 9.0 * q[..., 1:-5, :]
        - 45.0 * q[..., 2:-4, :]
        + 45.0 * q[..., 4:-2, :]
        - 9.0 * q[..., 5:-1, :]
        + q[..., 6:, :]
    ) * (rate / 60.0)
    fields = (q[..., 3:-3, :].transpose(1, 2, 0, 3), slopes.transpose(1, 2, 0, 3))
    grid, _ = interpolate(fields, np.broadcast_to(GRID, (batch, len(GRID))), rate)
    clock_ok = grid[..., 0, 0, None] * waves[None, None, :] > K_TAU
    free_ok = grid[..., 0, 1] > MEAN_FREE_PATH * grid[..., 0, 2]
    on = clock_ok & free_ok[..., None]
    used = np.any(on, axis=1)
    index = np.argmax(on, axis=1)
    predicted = np.where(used, GRID[index], 1.0)
    np.testing.assert_allclose(predicted, cut[0], rtol=0.0, atol=1.0e-12)
    if np.any(used & (index == 0)):
        raise ValueError("Initial RSA state requires a different control")
    upper = np.where(used, predicted, 0.0)
    lower = upper - STEP

    def value_at(t):
        z, _ = interpolate(fields, t, rate)
        return residual(z, waves)

    if np.any(used & np.all(value_at(lower) > 0.0, axis=-1)):
        raise ArithmeticError("Missing lower side of RSA bracket")
    for _ in range(46):
        mid = 0.5 * (lower + upper)
        after = np.all(value_at(mid) > 0.0, axis=-1)
        upper = np.where(after, mid, upper)
        lower = np.where(after, lower, mid)
    root = (upper + lower) * 0.5
    z, dt = interpolate(fields, root, rate)
    margin = residual(z, waves)
    branch = np.argmin(margin, -1)
    clock = branch == 0

    # At the second root the denominator is positive, so it cancels
    # from -F_p/F_t for F = u2/(5 u3) - 1.
    def condition(arr):
        return np.where(clock[..., None], arr[..., 0], arr[..., 1] - MEAN_FREE_PATH * arr[..., 2])

    slope = condition(dt)[..., 0]
    if np.any(used & (slope <= 0.0)):
        raise ArithmeticError("A local crossing is not transversal")
    grad = -condition(z)[..., 1:] / np.where(used, slope, 1.0)[..., None]
    grad = np.where(used[..., None], grad, 0.0)
    root = np.where(used, root, 1.0)
    branch = np.where(used, branch, -1)
    target = saves[0, :, None, :] > predicted[..., None]
    control = saves[0, :, None, :] > root[..., None]
    result = {
        "active": int(used.sum()),
        "clock": int((used & clock).sum()),
        "opacity": int((used & ~clock).sum()),
        "max_root_residual": float(abs(margin.min(-1)[used]).max(initial=0.0)),
        "min_other_margin": float(margin.max(-1)[used].min()) if used.any() else None,
        "max_lag_steps": float(((predicted - root) / STEP).max()),
        "changed_output_slots": int((target != control).sum()),
        "changed_modes": int(np.any(target != control, axis=-1).sum()),
    }
    return predicted, root, branch, np.moveaxis(grad, -1, 0), result


def load(path):
    with np.load(path, allow_pickle=False) as p:
        x = p["x" if "x" in p else "rows"]
        return x, analyze(p["table"], p["k"], p["cut"], p["saves"])


def compare(path, pairs):
    x, (_, _, branch, grad, center) = load(path)
    output = {"seed": center, "grid_spacing": float(STEP), "centered": {}}
    for pair in sorted(pairs):
        u, (raw, root, side, _, other) = load(pair)
        np.testing.assert_allclose(u.mean(0), x[0], atol=1.0e-13, rtol=1.0e-12)
        (d,) = np.flatnonzero(u[0] != u[1])
        width = u[0, d] - u[1, d]
        active = (branch[0] >= 0) & (side == branch[0]).all(0)

        def diagnostic(times, select=active):
            truth = grad[d, 0, select]
            denom = np.linalg.norm(truth)
            fd = (times[0, select] - times[1, select]) / width
            err = float(np.linalg.norm(fd - truth))
            return {
                "relative": float(err / denom) if denom else None,
                "absolute": err,
                "moving": int(np.count_nonzero(fd)),
                "modes": int(select.sum()),
            }

        output["centered"][pair.stem] = {
            "brackets": other,
            "parameter": int(d),
            "half_step": float(width / 2),
            "stable_active": int(active.sum()),
            "different_branch": int((side[0] != side[1]).sum()),
            "discrete_vs_continuous": diagnostic(raw),
            "continuous": diagnostic(root),
            "continuous_clock": diagnostic(root, active & (branch[0] == 0)),
            "continuous_opacity": diagnostic(root, active & (branch[0] == 1)),
        }
    return output


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("center", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("pairs", type=Path, nargs="*")
    args = ap.parse_args()
    result = compare(args.center, args.pairs)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(result["seed"])
