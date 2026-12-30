"""Opt-in endpoint using a fixed radial integration grid within its finite support."""

import time
import jax
import jax.numpy as jnp
import numpy as np

from . import pipeline
from .measure import digest


def choose(ratio, margin, cached, original):
    """Replace only out-of-support rows. Never borrow a validity test from another chain."""
    if not 0 < margin < 1 or ratio.ndim != 1:
        raise ValueError("Expected one physical distance ratio per chain")
    valid = jnp.isfinite(ratio) & (ratio > 0)
    outside = valid & (jnp.abs(ratio - 1) > margin)
    primary = cached()
    if primary.ndim != 3 or primary.shape[0] != len(ratio):
        raise ValueError("Expected one set of projected spectra per row")

    def use_moving():
        return jnp.where(outside[:, None, None], original(), primary)

    sky = jax.lax.cond(jnp.any(outside), use_moving, lambda: primary)
    # Invalid physics always remains invalid. The moving integral cannot
    # conceal a failed history or a nonfinite in-range common projection.
    return jnp.where(valid[:, None, None], sky, jnp.nan)


def table_storage(cache, info, single_tables):
    """Use the measured storage conversion without narrowing the interpolation grid."""
    from .common_endpoints import cheaper_storage

    size = sum(t.nbytes for t in cache.tables)
    if (
        info["storage"] != "float64"
        or size != info["table_bytes"]
        or not size
        or any(t.dtype != jnp.float64 for t in cache.tables)
    ):
        raise ValueError("Expected the FP64 master table and its byte count")
    if single_tables:
        cache, _, _ = cheaper_storage((cache, None, None))
    info.update(
        storage=str(cache.tables[0].dtype),
        table_bytes=sum(t.nbytes for t in cache.tables),
        master_table_bytes=size,
    )
    return cache


def build(solver, decode, host, prep, rows, moving, arrays, method, *, single_tables=False):
    from projection import common_grid
    from .common_endpoints import FIDUCIAL

    if rows not in (8, 16) or method is None:
        raise ValueError("The common projection requires a measured angular layout")
    before = time.perf_counter()
    fiducial = jnp.broadcast_to(jnp.asarray(FIDUCIAL, dtype=jnp.float64), (rows, 6))
    physical, background = jax.jit(lambda x: prep(host(x)))(fiducial)
    ss = solver.model.SS
    chi, measure = pipeline.geometry(ss, background[0], physical[-1])
    raw, (cache, _, low), info = common_grid.build(
        ss,
        solver.angular,
        chi[0],
        measure[0],
        method=method,
        lens_width=2,
        radials=3,
        context=arrays[1],
    )
    cache = table_storage(cache, info, single_tables)
    shared = pipeline.projection(decode, raw, rows)
    margin = info["schedule"]["margin"]
    inputs = jax.block_until_ready((arrays, cache, low))
    info.update(
        fiducial=FIDUCIAL,
        reference_sha256=digest((chi[0], measure[0])),
        group_width=rows,
        setup_s=time.perf_counter() - before,
        outside="original moving grid for that row",
    )

    def project(history, times, bg, inputs):
        full, cache, small = inputs
        grid, _ = pipeline.geometry(ss, bg[0], times)
        ratio = grid[:, 0] / cache.chi[0]

        def candidate():
            return shared(history, times, bg, (cache, full[1], small))[0]

        def native():
            return moving(history, times, bg, full)[0]

        c = choose(ratio, margin, candidate, native)
        return c, ratio

    return project, inputs, info


def audit(ratio, info, rounds, chains):
    """Cover accepted and rejected trial locations in the numerical-domain audit."""
    if ratio.shape != (rounds, 1, chains) or np.any(~np.isfinite(ratio)) or np.any(ratio <= 0):
        raise ValueError("Missing or invalid trial distance ratios")
    storage = info["storage"]
    if storage not in ("float32", "float64") or info["schedule"]["radials"] != 3:
        raise ValueError("Expected three radial families with recorded table precision")
    if storage == "float32" and (
        not info.get("table_bytes") or 2 * info["table_bytes"] != info.get("master_table_bytes")
    ):
        raise ValueError("Missing or inconsistent FP32 radial table size")
    margin = info["schedule"]["margin"]
    outside = np.abs(ratio - 1) > margin
    return dict(
        table_dtype=storage,
        proposals=ratio.size,
        minimum=float(ratio.min()),
        maximum=float(ratio.max()),
        moving_fallback=int(np.count_nonzero(outside)),
        fallback_per_chain=outside.sum((0, 1)).tolist(),
    )
