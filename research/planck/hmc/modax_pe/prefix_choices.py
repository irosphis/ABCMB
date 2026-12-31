"""Identify the first discrete changes between two equal-seed, pre-fit prefixes."""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from foreground import conditional

from modax_pe.foreground_audit import chosen, linear, linear_candidates, recover


def load_prefix(folder, count):
    info = json.loads((folder / "summary.json").read_text())
    if not (info["multiple_try"] and info["foreground"] == 512 and count % info["block"] == 0):
        raise ValueError("Use full blocks from a 512-candidate multiple-try run")
    fields = (
        "x",
        "fg_y",
        "fg_delta",
        "fg_ratio",
        "fg_count",
        "fg_pool",
        "fg_accept",
        "accepted",
        "trial",
        "keys",
        "p0",
    )
    hist = {k: [] for k in fields}
    for i in range(count // info["block"]):
        with np.load(folder / f"block_{i:04d}.npz") as record:
            for k in fields:
                hist[k].append(record[k])
    d = {k: np.concatenate(values) for k, values in hist.items()}
    with np.load(folder / "initial.npz") as f:
        d["start"] = f["x"]
    prev = np.concatenate((d["start"][None], d["x"][:-1]))
    d["old"] = np.where(d["accepted"][..., None], d["trial"][:, -1], prev)
    d["mass"] = d["fg_pool"][..., 0]
    np.testing.assert_allclose(
        d["x"], np.where(d["fg_accept"][..., None], d["fg_y"], d["old"]), atol=2.0e-10, rtol=2.0e-12
    )
    return info, d


def compare(folder, other, data):
    count = 64
    sa, a = load_prefix(folder, count)
    sb, b = load_prefix(other, count)
    if sb["warm_frame"]["rounds"] != count or sa.get("warm_frame"):
        raise ValueError("The second run must fit the metric after the common prefix")
    for field in ("seed", "chains", "names", "center", "block", "metric_sha256", "origin_sha256"):
        if sa[field] != sb[field]:
            raise ValueError(f"Mismatch in {field}")
    for name in ("start", "p0", "keys"):
        np.testing.assert_array_equal(a[name], b[name])
    spec = json.loads((Path(__file__).parents[2] / "nuisance.json").read_text())
    prepare, lo, hi, _ = conditional(data, sa["names"], np.asarray(sa["center"]), spec)
    chains = sa["chains"]
    noise = linear_candidates(sa["seed"], chains)

    @jax.jit
    def factors(x):
        return prepare(x, jnp.zeros((len(x), 4, 2509), dtype=jnp.float64))[1]

    for obs in (a, b):
        labels = []
        for i in range(0, count, 4):
            z, pick = jax.device_get(noise(jnp.arange(i, i + 4, dtype=jnp.int32)))
            z = z.reshape(-1, 18, 512)
            d = {
                k: obs[k][i : i + 4].reshape((-1, *obs[k].shape[2:]))
                for k in ("x", "old", "fg_y", "fg_delta", "fg_ratio", "fg_count", "mass")
            }
            L = np.asarray(factors(d["x"]))
            ok = d["fg_count"] > 0
            recover(L, d, z, pick.ravel(), np.asarray(lo), np.asarray(hi), True)
            slot, _, _ = chosen(
                L, linear(d["fg_y"]) - linear(d["old"]), z, d["fg_ratio"] - d["fg_delta"], ok
            )
            labels.append(np.where(ok, slot, -1).reshape(4, chains))
        obs["slot"] = np.concatenate(labels)

    out = {}
    for field in ("fg_count", "slot", "fg_accept", "accepted"):
        diff = a[field] != b[field]
        where = np.argwhere(diff)
        if not len(where):
            out[field] = {"changed": 0}
            continue
        i, j = map(int, where[0])
        out[field] = dict(
            changed=len(where),
            round=i + 1,
            chain=j + 1,
            counts=[int(d["fg_count"][i, j]) for d in (a, b)],
            slots=[int(d["slot"][i, j]) for d in (a, b)],
            max_proposal_change=float(abs(a["fg_y"][i, j] - b["fg_y"][i, j]).max()),
        )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("original", "fitted", "data", "output"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    if not jax.config.x64_enabled or jax.default_backend() != "cpu":
        raise ValueError("Replay the streams on CPU with x64 enabled")
    result = compare(args.original, args.fitted, args.data)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
