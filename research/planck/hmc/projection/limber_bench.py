"""Replay linear lensing on ABCMB histories with moving-time sensitivities."""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple
import time

import jax
import jax.numpy as jnp
import numpy as np
from abcmb.utils.batching import jvp_stage, pad_directions
from scipy.interpolate import CubicSpline

from . import lens_map, primordial, spline_blocks

PARAMS = ("A_s", "n_s", "h", "omega_m", "omega_r", "omega_Lambda")
ACTIVE = np.array([True] * 4 + [False] * 2)


class Matter(NamedTuple):
    k: jax.Array
    lna: jax.Array
    delta_m: jax.Array


class Grid(NamedTuple):
    lna_rec: jax.Array
    tau0: jax.Array
    clock: jax.Array
    rate: jax.Array

    def _at(self, t, values):
        # Each time-dependent derivative was captured *at the moving knot*.
        # Only the exact same time queries are valid in this replay.
        u = (1.0 - t / self.lna_rec) * (len(values) - 1)
        knot = jnp.rint(u).astype(jnp.int32)
        valid = (knot >= 0) & (knot < len(values)) & (abs(u - knot) < 1.0e-8)
        return jnp.where(valid, values[knot], jnp.nan)

    def tau(self, t):
        return self._at(t, self.clock)

    def aH(self, t, params):
        return self._at(t, self.rate)


def capture(path, ss, pt, z, dpt, dz, dp):
    """Save real numerical inputs before lensing. No pickled solver or executable."""

    def sample(t, b, p):
        times = jnp.linspace(b.lna_rec, 0.0, ss.n_lna_lensing)
        return dict(
            k=t.k,
            lna=t.lna,
            delta_m=t.delta_m,
            lna_rec=b.lna_rec,
            tau0=b.tau0,
            clock=jax.vmap(b.tau)(times),
            rate=jax.vmap(lambda a: b.aH(a, p))(times),
        )

    v, dv = jvp_stage(jax.vmap(sample), (pt, *z), (dpt, *dz))
    data = {k: np.concatenate((v[k][None], dv[k])) for k in v}
    for k in PARAMS:
        data[k] = np.concatenate((z[1][k][None], dp[k]))
    groups = ss.ksets.ksets
    data.update(
        matrix=ss.k_delta_matrix,
        x=ss.lnk_fine,
        pivot=ss.k_pivot,
        ells=ss.lensing_ells,
        counts=[g.n for g in groups],
        edges=[g.k_hi for g in groups],
    )
    np.savez_compressed(path, **data)


def load(path):
    with np.load(path, allow_pickle=False) as src:
        a = {k: src[k] for k in src.files}
    if not all(np.isfinite(v).all() for v in a.values()) or a["delta_m"].shape != (5, 2, 500, 200):
        raise ValueError("Require finite ABCMB matter tables and four directions at two points")
    x, m = a["x"], a["matrix"]
    if (
        m.shape != (2000, 184)
        or x.shape != (2000,)
        or not np.array_equal(a["ells"], np.arange(2, 3763))
    ):
        raise ValueError("Expected the full Planck lensing grid")
    groups = tuple(
        SimpleNamespace(n=i, k_hi=v) for i, v in zip(a["counts"], a["edges"], strict=True)
    )
    ss = SimpleNamespace(
        nonlinear=False,
        ksets=SimpleNamespace(ksets=groups),
        k_pivot=float(a["pivot"]),
        lnk_fine=jnp.asarray(x),
        k_delta_matrix=m,
        n_k_cmb=m.shape[1],
        n_lna_lensing=500,
        lensing_ells=jnp.asarray(a["ells"]),
    )
    maps = lens_map.Maps(*jax.device_put((m, CubicSpline(x, m, axis=0)(x, 1), np.empty(0))))
    blocks = spline_blocks.build(ss, maps.multipoles)
    data = (
        Matter(*(a[k] for k in Matter._fields)),
        Grid(*(a[k] for k in Grid._fields)),
        {k: a[k] for k in PARAMS},
    )
    return ss, maps, blocks, jax.device_put(data)


def evaluate(ss, moments):
    def run(maps, inputs):
        pt, bg, p = jax.tree.map(lambda x: x[0], inputs)
        dpt, dbg, dp = jax.tree.map(lambda x: x[1:], inputs)
        if moments:
            return primordial.columns(ss, maps, pt, (bg, p), dpt, (dbg, None), dp, bounded=True)

        def single(t, b, params):
            return lens_map.potential(
                lens_map.LinearLens(ss, maps), ss.lensing_ells, t, b, params, bounded=True
            )

        return jvp_stage(jax.vmap(single), (pt, bg, p), (*pad_directions((dpt, dbg), ACTIVE), dp))

    return jax.jit(run)


def replay(source, out, count):
    if count < 3 or count % 3 or not jax.config.x64_enabled:
        raise ValueError("Use a positive multiple of three and FP64")
    out.mkdir(parents=True, exist_ok=False)
    ss, maps, blocks, data = load(source)
    jax.block_until_ready((maps, blocks, data))
    baseline = evaluate(ss, False)
    moments = evaluate(ss, True)
    variants = dict(direct=(baseline, maps), moments=(moments, maps), panels=(moments, blocks))
    device = jax.devices()[0]
    meta = dict(
        device=device.device_kind,
        backend=device.platform,
        jax=jax.__version__,
        input_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        arms={},
    )
    outputs = {}
    for key, (fn, table) in variants.items():
        start = time.perf_counter()
        compiled = fn.lower(table, data).compile()
        build = time.perf_counter() - start
        start = time.perf_counter()
        value = jax.block_until_ready(fn(table, data))
        elapsed = time.perf_counter() - start
        if any(x.devices() != {device} for x in value):
            raise ValueError("Mismatched physical device")
        outputs[key] = tuple(map(np.asarray, value))
        meta["arms"][key] = dict(
            compile_s=build,
            first_after_compile_s=elapsed,
            temp_bytes=compiled.memory_analysis().temp_size_in_bytes,
            table_bytes=sum(x.nbytes for x in jax.tree.leaves(table)),
            warm_s=[],
        )
    order = list(variants)
    for i in range(count):
        for key in order:
            fn, table = variants[key]
            start = time.perf_counter()
            value = jax.block_until_ready(fn(table, data))
            meta["arms"][key]["warm_s"].append(time.perf_counter() - start)
        order = order[1:] + order[:1]
    ref = outputs["direct"]
    for name, (pp, dpp) in outputs.items():
        if not np.isfinite(dpp).all() or not np.all(pp > 0):
            raise ArithmeticError("Invalid potential or gradient")
        np.testing.assert_allclose(pp, ref[0], rtol=1e-10)
        np.testing.assert_allclose(dpp / ref[0], ref[1] / ref[0], rtol=1e-9, atol=1e-9)
        row = meta["arms"][name]
        row.update(
            median_s=float(np.median(row["warm_s"])),
            relative_l2=[
                float((np.linalg.norm(x - y, axis=-1) / np.linalg.norm(y, axis=-1)).max())
                for x, y in zip((pp, dpp), ref, strict=True)
            ],
        )
        print(name, row["median_s"], row["temp_bytes"], row["relative_l2"], flush=True)
        np.savez(out / (name + ".npz"), pp=pp, dpp=dpp)
    (out / "summary.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--count", type=int, default=12)
    args = parser.parse_args()
    replay(args.source, args.out, args.count)
