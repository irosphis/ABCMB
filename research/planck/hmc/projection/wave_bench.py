"""Time the moving coarse-to-fine wave product and the two radial sums on real inputs."""

import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
from abcmb.utils.batching import jvp_stage

from . import channels, shared_sky as shared


def capture(path, ss, pt, z, dpt, dz):
    """Save numeric inputs before wave refinement. No Bessel tables or executables."""
    settings = shared.Schedule(radials=2, bounded=True)

    def inputs(t, b, p):
        return jax.vmap(lambda a, x, y: channels.coarse(ss, a, x, y))(t, b, p)

    _, chi, measure = jax.jit(inputs)(pt, *z)

    def shift(t, b, p):
        fields, r, _ = inputs(t, b, p)
        return jax.vmap(lambda v, d: shared.shift_time(v, d, chi[0], measure[0], settings))(
            fields, r
        )

    @jax.jit
    def packed(t, z, dt, dz):
        (field, s), (df, ds) = jvp_stage(shift, (t, *z), (dt, *dz))
        return jnp.concatenate((field[None], df)), s, ds

    fields, s, ds = packed(pt, z, dpt, dz)
    np.savez_compressed(
        path,
        k=ss.k_axis_transfer,
        m=ss.k_node_matrix,
        idx=ss.lensing_ells_indices,
        pol=ss.scale_pol,
        chi=chi[0],
        measure=measure[0],
        fields=fields,
        s=s,
        ds=ds,
    )


def spectral_product(ss, cache, blocks, setting, x, s, ds, amp, tilt, da, dn, reduce):
    """Rescaled term only. Both arms omit the same native long-wave supplement."""
    from . import long_waves, wave_sum

    size = 128
    p = dict(A_s=amp, n_s=tilt)
    dp = dict(A_s=da, n_s=dn)
    if reduce:
        q = wave_sum.weights(ss, s, ds, p, dp, size)
        return shared.apply(ss, cache, blocks, setting, x, s, ds, quadrature=q)
    tr = shared.apply(ss, cache, blocks, setting, x, s, ds)

    def direct(transfer, scale, params):
        q = ss.k_axis_transfer / scale
        return long_waves.integral(
            transfer, q, ss.k_pivot, params, long_waves.blue(q, ss.k_axis_transfer[size - 1])
        )

    args = tr[0], s, p
    seeds = (jnp.pad(tr[1:], ((0, 2),) + (4 * ((0, 0),))), jnp.pad(ds, ((0, 2), (0, 0))), dp)
    v, d = jax.vmap(
        lambda *args_dot: jax.jvp(jax.vmap(direct), args, args_dot), out_axes=(None, 0)
    )(*seeds)
    return jnp.concatenate((v[None], d))


def replay(source, out, count, power=None):
    if count < 2 or count % 2 or not jax.config.x64_enabled:
        raise ValueError("Use an even number of warm calls and FP64 geometry")
    out.mkdir(exist_ok=True, parents=True)
    with np.load(source, allow_pickle=False) as f:
        data = {k: jnp.asarray(f[k]) for k in f.files}
    ss = SimpleNamespace(
        k_axis_transfer=data["k"],
        k_node_matrix=data["m"],
        lensing_ells_indices=data["idx"],
        scale_pol=data["pol"],
        use_bessel_tables=True,
        ksets=True,
    )
    cfg = shared.Schedule(radials=2, bounded=True)
    fields, scales, ds = (data[k] for k in ("fields", "s", "ds"))
    if fields.shape[:3] != (5, 2, 4) or ds.shape != (4, 2) or fields.dtype != jnp.float64:
        raise ValueError("Expect two physical rows, four dynamical directions and four sources")
    t0 = perf_counter()
    blocks, cache = shared.build(ss, data["chi"], data["measure"], cfg)
    dev = jax.devices()[0]
    args = jax.block_until_ready((cache, fields, scales, ds))
    meta = dict(
        device=dev.device_kind,
        jax=jax.__version__,
        backend=dev.platform,
        sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        setup_s=perf_counter() - t0,
        fields=list(fields.shape),
        tiles=[list(map(int, x)) for x in blocks],
        arms={},
    )

    prec = ("float64", "float32")
    labels = prec
    if power is not None:
        extra = json.loads(power.read_text())
        ss.k_pivot = float(extra["k_pivot"])
        keys = ("A_s", "n_s", "dA_s", "dn_s")
        args = jax.block_until_ready((*args, *(jnp.asarray(extra[k]) for k in keys)))
        labels = tuple(f"{t}_{style}" for t in prec for style in ("full", "reduce"))
        meta.update(
            power_sha256=hashlib.sha256(power.read_bytes()).hexdigest(),
            native_size=128,
            integral="rescaled term",
        )

    def make(name):
        precision, _, how = name.partition("_")
        setting = replace(cfg, wave_precision=precision)
        if power is not None:

            def run(cache, x, s, ds, *pars):
                return spectral_product(
                    ss, cache, blocks, setting, x, s, ds, *pars, how == "reduce"
                )

            return jax.jit(run)
        return jax.jit(lambda cache, x, s, ds: shared.apply(ss, cache, blocks, setting, x, s, ds))

    def timed(fn):
        t = perf_counter()
        val = jax.block_until_ready(fn(*args))
        return val, perf_counter() - t

    kernels = {}
    refs = {}
    for name in labels:
        t = perf_counter()
        fn = kernels[name] = make(name).lower(*args).compile()
        build = perf_counter() - t
        val, first = timed(fn)
        if val.devices() != {dev} or val.dtype != jnp.float64 or not np.isfinite(val).all():
            raise ArithmeticError("Invalid transfer matrix")
        refs[name] = np.asarray(val)
        meta["arms"][name] = dict(
            build_s=build,
            first_s=first,
            temp_bytes=fn.memory_analysis().temp_size_in_bytes,
            seconds=[],
        )
        print("Wave product", name, build, first, flush=True)
        del val
    for i in range(count):
        for name in tuple(kernels)[:: 1 if i % 2 == 0 else -1]:
            y, s = timed(kernels[name])
            meta["arms"][name]["seconds"].append(s)
            del y
    for entry in meta["arms"].values():
        entry["median_s"] = float(np.median(entry["seconds"]))

    def norm(x):
        return np.linalg.norm(x, axis=(-2, -1))

    if power is None:
        ref = refs["float64"]
        relative = norm(ref - refs["float32"]) / norm(ref)
        meta["relative_TE"] = relative.tolist()
        meta["ratio"] = meta["arms"]["float64"]["median_s"] / meta["arms"]["float32"]["median_s"]
    else:
        meta["ratio"] = {}
        relative = []
        for t in prec:
            a, b = t + "_full", t + "_reduce"
            ref = refs[a]
            relative.append(norm(ref - refs[b]) / norm(ref))
            meta["ratio"][t] = meta["arms"][a]["median_s"] / meta["arms"][b]["median_s"]
        relative = np.stack(relative)
        meta["relative_TT_TE_EE"] = relative.tolist()
    (out / "summary.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
    print("Wave ratio, maximum column discrepancy", meta["ratio"], relative.max(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--count", type=int, default=8)
    p.add_argument(
        "--power",
        type=Path,
        help="Replay the weighted rescaled integral with these primordial seeds",
    )
    a = p.parse_args()
    replay(a.source, a.out, a.count, a.power)
