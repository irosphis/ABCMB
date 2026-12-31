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


def replay(ss, inputs, solve, groups, indices, source, out):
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
