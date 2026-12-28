"""Check physical boundary times, moving output terms and discrete RSA crossings."""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from modax_pe import events


def read(path):
    with np.load(path) as f:
        key = "x" if "x" in f else "rows"
        return tuple(jnp.asarray(f[k]) for k in ("table", "start", "cut", "saves", "k", key))


@jax.jit
def extract(table, start, cut, saves, k, x):
    grid = events.nodes(table, 512)
    edges, valid = events.boundaries(grid, k, start, cut, 512)
    roots = jnp.stack(edges[:-1], -1)
    residuals = []
    for t, q in zip(edges[1:3], (30.0, 31.0), strict=True):
        tau = events.sample(grid, t[0], 512)[..., 0]
        residuals.append(jnp.max(jnp.where(t[0] < 0.0, jnp.abs(k * tau / q - 1.0), 0.0)))
    return roots, valid, saves, jnp.stack(residuals)


def errors(actual, ref):
    denom = np.linalg.norm(ref)
    return {
        "max_abs": float(np.max(abs(actual - ref))),
        "relative_l2": float(np.linalg.norm(actual - ref) / denom) if denom > 0 else None,
    }


@jax.jit
def continuous(times, k):
    """Differentiate both Newton updates, holding the bracketing index fixed."""

    def roots(samples):
        grid = events.hermite_nodes(samples[..., None], 512)
        return jnp.stack([events.crossing(grid, k, q, 512) for q in (30.0, 31.0)], -1)

    def along(d):
        return jax.jvp(lambda t: roots(t[None])[0], (times[0],), (d,))[1]

    return roots(times)[1:], jax.vmap(along)(times[1:])


def compare(data, pairs):
    base = read(data)
    if base[0].shape[:2] != (5, 2):
        raise ValueError("Expected two physical rows with four directions")
    cols, ok, times, residual = jax.device_get(extract(*base))
    if not ok.all() or residual.max() > 1.0e-10:
        raise ArithmeticError("Invalid physical threshold")
    tau = base[0][..., 0]
    manual, traced = jax.device_get(continuous(tau, base[4]))
    np.testing.assert_allclose(manual, traced, rtol=1.0e-10, atol=1.0e-10)
    result = {
        "newton_jvp": errors(traced, manual),
        "implicit_max_residual": float(residual.max()),
        "active": (cols[0] < 0.0).sum(axis=(0, 1)).tolist(),
        "differences": [],
    }
    for path in pairs:
        fd = read(path)
        np.testing.assert_array_equal(base[4], fd[4])
        center = np.asarray(base[-1][0])
        x = np.asarray(fd[-1])
        np.testing.assert_allclose(x.mean(0), center, rtol=1.0e-13, atol=0.0)
        changed = np.flatnonzero(x[0] != x[1])
        if len(changed) != 1 or changed[0] >= 4:
            raise ValueError("Use a centered difference in a physical evolution parameter")
        j = int(changed[0])
        delta = x[0, j] - x[1, j]
        z, good, s, res = jax.device_get(extract(*fd))
        if not good.all() or res.max() > 1.0e-10:
            raise ArithmeticError("Invalid displaced threshold")
        item = {
            "direction": j,
            "step": float(delta / 2.0),
            "grid_flips": int(np.count_nonzero(z[0, 0, :, 3] != z[0, 1, :, 3])),
        }
        # Isolate FD error already present in the ABCMB conformal-time
        # samples. Propagate that secant through the same local root map.
        secant = (fd[0][0, :1, :, 0] - fd[0][0, 1:, :, 0]) / delta
        observed_tau = jnp.stack((tau[0, :1], secant))
        predicted, _ = jax.device_get(continuous(observed_tau, fd[4]))
        for a, key in enumerate(("initial", "ufa", "fluid")):
            active = (cols[0, 0, :, a] < 0.0) & (z[0, :, :, a] < 0.0).all(0)
            observed = (z[0, 0, :, a] - z[0, 1, :, a]) / delta
            item[key] = errors(observed[active], cols[j + 1, 0, active, a])
            if a:
                item[key]["residual_after_tau_secant"] = errors(
                    observed[active], predicted[0, 0, active, a - 1]
                )
        item["saves"] = errors((s[0, 0] - s[0, 1]) / delta, times[j + 1, 0])
        print(
            j,
            item["step"],
            item["ufa"]["relative_l2"],
            item["fluid"]["relative_l2"],
            item["grid_flips"],
            flush=True,
        )
        result["differences"].append(item)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("pairs", nargs="+", type=Path)
    args = p.parse_args()
    result = compare(args.data, args.pairs)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
