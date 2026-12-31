"""Compare complete high-wave reductions on a second pass over real source solves."""

import time

import jax
import jax.numpy as jnp
import numpy as np
from abcmb.utils import bessel
from projection import shared_sky, wave_sum

from . import pipeline
from .common_endpoints import FIDUCIAL
from .thermal_device_replay import timed, write
from .time_replay import initialize


def data_for_projection(ss, chi, measure):
    """Consume directly emitted observable histories on the original time and wave grid."""
    spec = shared_sky.Schedule(bounded=True, reduce_waves=True)

    @jax.jit
    def prepare(h, positions, z):
        if h.shape != (1, len(positions[0]), 200, 500, 5) or ss.n_k_cmb != 184:
            raise ValueError("Use one scalar sky with the retained observer for every row")
        # (mode, time, observable) to (observable, time, mode).
        raw = h[0, :, :184, :-1, :4].transpose(0, 3, 2, 1)

        def one(fields, t, bg):
            distances = bg.tau0 - bg.tau(t[:-1])
            return shared_sky.shift_time(fields, distances, chi, measure, spec)

        fields, scales = jax.vmap(one)(raw, positions[0], z[0])
        w = wave_sum.weights(ss, scales, None, z[1], None, 128)
        return fields, scales, w

    return prepare


def complement(ss, modes, chi):
    """Native low waves and linear lensing. Bound scratch to two skies at a time."""
    from projection import long_waves
    from .source_tiles import decoder

    spec = shared_sky.Schedule(bounded=True, reduce_waves=True)
    aux, low = long_waves.make(ss, chi, spec, width=128, cuda=False)
    decode = decoder(modes)

    def pair(inputs):
        raw, t, z, s = inputs
        pt, _ = decode(raw[None], t[None], z, None)
        pp = jax.lax.map(lambda a: ss.lensing_Cl(ss.lensing_ells, *a), (pt, *z))
        weights = wave_sum.weights(ss, s, None, z[1], None, 128, tail=True)
        native = low(aux, z, None, pt, None)
        return wave_sum.integrate(native, weights)[0], pp

    @jax.jit
    def observe(raw, t, z, s):
        pairs = jax.tree.map(lambda a: a.reshape(-1, 2, *a.shape[1:]), (raw[0], t[0], z, s))
        return jax.tree.map(lambda a: a.reshape(len(s), *a.shape[2:]), jax.lax.map(pair, pairs))

    return observe


def capture(ss, inputs, solve, prepare, chi, funcs, tables, source, width, request):
    """Export both primary predictions and a fresh potential for the host score audit."""
    import hashlib

    rows, modes, dest = request
    if rows.shape != (32, 27) or width != 16 or modes.shape != (200,):
        raise ValueError("Use the 16 held-out physical pairs on the pinned grid")
    observe = complement(ss, modes, chi)
    collected = []
    for i in (0, 16):
        state, z = inputs(rows[i : i + width, :6])
        h, status, _ = jax.block_until_ready(solve(*state, z[0], None))
        if not bool(jnp.all((status[..., 0] == 0) & (status[..., 3] == h.shape[3]))):
            raise ArithmeticError("Incomplete matched physical solve")
        args = jax.block_until_ready(prepare(h, state[-1], z[0]))
        if not bool(jnp.all(jnp.abs(args[1] - 1) <= 0.06)):
            raise ArithmeticError("Matched position requires a moving fallback")
        high = jnp.stack([fn(t, *args)[0] for fn, t in zip(funcs, tables, strict=True)])
        low, pp = observe(h, state[-1], z[0], args[1])
        if high.shape != (2, width, 3, 130) or low.shape != (width, 3, 36):
            raise ValueError("Incorrect high or low wave node layout")
        both = high.at[..., : low.shape[-1]].add(low[None])
        collected.append(jax.device_get((both, pp, low, args[1])))
        print("Matched physical positions", i + width, flush=True)
    raw, pp, low, scales = (
        np.concatenate(v, axis=1 if i == 0 else 0)
        for i, v in enumerate(zip(*collected, strict=True))
    )
    if pp.shape != (32, len(ss.lensing_ells)) or not all(
        np.isfinite(v).all() for v in (raw, pp, low, scales)
    ):
        raise ArithmeticError("Invalid matched spectra")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    with tmp.open("wb") as f:
        np.savez(
            f,
            raw=raw,
            rows=rows,
            pp=pp,
            low=low,
            scales=scales,
            idx=ss.lensing_ells_indices,
            angle=ss.lensing_ells,
            out=ss.ells,
        )
    tmp.replace(dest)
    return dict(
        stream_sha256=source,
        count=len(rows),
        width=width,
        input_sha256=hashlib.sha256(rows.tobytes()).hexdigest(),
        nodes_sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),
    )


def replay(ss, inputs, solve, groups, indices, source, out, *, matched=None, source_path="direct"):
    """For each cosmology use the same fields for both arms. Exclude source generation."""
    device = jax.devices()[0]
    ast = time.perf_counter()
    fiducial = jnp.broadcast_to(jnp.asarray(FIDUCIAL), (len(groups[0]), 6))
    physical, bg = inputs(np.asarray(fiducial))
    chi, measure = (a[0] for a in pipeline.geometry(ss, bg[0], physical[-1]))
    grid = dict(
        k=ss.k_axis_transfer,
        m=ss.k_node_matrix,
        pol=ss.scale_pol,
        idx=ss.lensing_ells_indices,
        chi=chi,
        measure=measure,
    )
    funcs, tables, details = initialize(grid)
    prepare = data_for_projection(ss, chi, measure)
    ell = bessel.table_ells(ss.lensing_ells_indices)
    weight = ell * (ell + 1.0)
    base = dict(
        backend=device.platform,
        device=device.device_kind,
        jax=jax.__version__,
        stream_sha256=source,
        source_path=source_path,
        groups=indices.tolist(),
        width=len(groups[0]),
        methods=["full", "panels"],
        order=["TT", "TE", "EE"],
        setup_s=time.perf_counter() - ast,
        warm=[],
        **details,
    )
    write(out, base)
    for i, rows in enumerate(groups):
        state, z = inputs(rows)
        h, status, _ = jax.block_until_ready(solve(*state, z[0], None))
        ok = jnp.all((status[..., 0] == 0) & (status[..., 3] == h.shape[3]))
        args = jax.block_until_ready(prepare(h, state[-1], z[0]))
        if not bool(ok & jnp.all(jnp.isfinite(args[1]))):
            raise ArithmeticError("Incomplete solve or invalid optical distances")
        times = [[], []]
        results = [None, None]
        order = (0, 1) if i == 0 else ((0, 1, 1, 0) if i % 2 == 1 else (1, 0, 0, 1))
        for j in order:
            results[j], elapsed = timed(funcs[j], tables[j], *args)
            if results[j].devices() != {device}:
                raise ValueError("Primary reduction left the configured device")
            times[j].append(elapsed)
        a, b = results

        def norm(v):
            return jnp.linalg.norm(v * weight, axis=-1)

        error = np.asarray(jnp.max(norm(b - a) / norm(a), axis=(0, 1)))
        if not np.isfinite(error).all():
            raise ArithmeticError("Nonfinite projected spectrum or reference")
        rec = dict(index=int(indices[i]), trial_s=times, node_D_max_relative_l2=error.tolist())
        if i == 0:
            base["cold"] = rec
            base["compiled_temp_bytes"] = [
                f.lower(t, *args).compile().memory_analysis().temp_size_in_bytes
                for f, t in zip(funcs, tables, strict=True)
            ]
        else:
            base["warm"].append(rec)
        base["process_peak_bytes"] = (device.memory_stats() or {}).get("peak_bytes_in_use")
        print("Time basis", indices[i], np.mean(times, axis=1), max(error), flush=True)
        write(out, base)
    t = np.mean([x["trial_s"] for x in base["warm"]], axis=-1)
    base.update(
        median_s=np.median(t, axis=0).tolist(),
        paired_median=float(np.median(t[:, 0] / t[:, 1])),
        faster=int(np.sum(t[:, 0] > t[:, 1])),
    )
    write(out, base)
    if matched is not None:
        base["matched"] = capture(
            ss, inputs, solve, prepare, chi, funcs, tables, source, len(groups[0]), matched
        )
        write(out, base)
