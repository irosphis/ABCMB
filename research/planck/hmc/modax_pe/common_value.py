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


def bind_products(raw, info, fp32_source_products):
    """Bind only the measured four-product path. The moving fallback stays independent."""
    if not fp32_source_products:
        if info.get("time_projection") is not None:
            raise ValueError("Time panels require FP32 source products")
        return raw
    from functools import partial
    from projection.source_product import PRODUCTS

    if info.get("storage") != "float32" or info["schedule"]["radials"] != 3:
        raise ValueError("FP32 source products require three FP32 radial families")
    info["source_products"] = "separate32"
    return partial(raw, product=PRODUCTS["separate32"])


def check_products(info):
    product = info.get("source_products")
    if product is not None and (product != "separate32" or info.get("storage") != "float32"):
        raise ValueError("Inconsistent source product precision")
    if info.get("time_projection") is not None:
        from projection.time_panels import metadata

        if product != "separate32" or any(
            info.get(k) != v for k, v in metadata(info.get("tiles", ())).items()
        ):
            raise ValueError("Invalid time basis or projected radial layout")
    return product


def check_residual(info):
    record = info.get("lens_residual")
    if record is None:
        return None
    fraction = record.get("fraction")
    if (
        type(fraction) is not float
        or fraction not in (1.0, 0.125)
        or info["method"] != "offset-batch"
        or record.get("weighting") != ("full" if fraction == 1.0 else "c2-last-fifth")
        or record.get("wigner_dtype") != "float64"
        or not record.get("table_bytes", 0) > 0
        or len(record.get("weights_sha256", "")) != 64
    ):
        raise ValueError("Invalid angular correction record")
    return fraction


def residual_context(ss, geometry, fraction, method):
    """Keep the native moving-grid fallback independent of the shared-grid lens choice."""
    from projection import angular

    if fraction is None:
        return (), None
    if method != "offset-batch" or type(fraction) is not float or fraction not in (0.125, 1.0):
        raise ValueError("Unsupported lensing range or launch method")
    if isinstance(geometry, angular.CorrectionGeometry) or geometry[0].dtype != jnp.float64:
        raise ValueError("The fallback must retain the full, original FP64 Wigner table")
    # At full range the residual simply views the existing geometry under a new type.
    lens = (
        angular.CorrectionGeometry(*geometry)
        if fraction == 1.0
        else angular.geometry(ss, block=geometry[0].shape[-1], fraction=fraction)
    )
    info = dict(
        fraction=fraction,
        weighting="full" if fraction == 1.0 else "c2-last-fifth",
        wigner_dtype="float64",
        table_bytes=lens[0].nbytes,
        weights_sha256=digest(lens[1]),
    )
    return (() if fraction == 1.0 else lens), info


def build(
    solver,
    decode,
    host,
    prep,
    rows,
    moving,
    arrays,
    method,
    *,
    single_tables=False,
    fp32_source_products=False,
    project_time=False,
    residual_fraction=None,
):
    from projection import angular, common_grid
    from .common_endpoints import FIDUCIAL

    if rows not in (8, 16) or method is None:
        raise ValueError("The common projection requires a measured angular layout")
    before = time.perf_counter()
    fiducial = jnp.broadcast_to(jnp.asarray(FIDUCIAL, dtype=jnp.float64), (rows, 6))
    physical, background = jax.jit(lambda x: prep(host(x)))(fiducial)
    ss = solver.model.SS
    chi, measure = pipeline.geometry(ss, background[0], physical[-1])
    extra, residual = residual_context(ss, arrays[1][0], residual_fraction, method)
    ctx = arrays[1]
    if residual is not None:
        angles = angular.CorrectionGeometry(*ctx[0]) if residual_fraction == 1.0 else extra
        ctx = (angles, ctx[1])
    raw, (cache, _, low), info = common_grid.build(
        ss,
        solver.angular,
        chi[0],
        measure[0],
        method=method,
        lens_width=2,
        radials=3,
        context=ctx,
        single_tables=single_tables,
        project_time=project_time,
        residual=residual is not None,
    )
    if residual is not None:
        info["lens_residual"] = residual
        check_residual(info)
    shared = pipeline.projection(decode, bind_products(raw, info, fp32_source_products), rows)
    margin = info["schedule"]["margin"]
    inputs = jax.block_until_ready((arrays, cache, low if residual is None else (low, extra)))
    info.update(
        fiducial=FIDUCIAL,
        reference_sha256=digest((chi[0], measure[0])),
        # The rescaled branch and the fallback both read full[1].
        primary_matrix_sha256=digest(arrays[1][1].multipoles),
        group_width=rows,
        setup_s=time.perf_counter() - before,
        outside="original moving grid for that row",
    )

    def project(history, times, bg, inputs):
        full, cache, small = inputs
        grid, _ = pipeline.geometry(ss, bg[0], times)
        ratio = grid[:, 0] / cache.chi[0]

        def candidate():
            optics = full[1]
            auxiliary = small
            if residual is not None:
                auxiliary, extra = small
                angles = (
                    angular.CorrectionGeometry(*optics[0]) if residual_fraction == 1.0 else extra
                )
                optics = (angles, optics[1])
            return shared(history, times, bg, (cache, optics, auxiliary))[0]

        def native():
            return moving(history, times, bg, full)[0]

        c = choose(ratio, margin, candidate, native)
        return c, ratio

    return project, inputs, info


def audit(ratio, info, rounds, chains):
    """Cover accepted and rejected trial locations in the numerical-domain audit."""
    if ratio.shape != (rounds, 1, chains) or np.any(~np.isfinite(ratio)) or np.any(ratio <= 0):
        raise ValueError("Missing or invalid trial distance ratios")
    check_products(info)
    check_residual(info)
    storage = info["storage"]
    if storage not in ("float32", "float64") or info["schedule"]["radials"] != 3:
        raise ValueError("Expected three radial families with recorded table precision")
    if (
        storage == "float32"
        and info.get("time_projection") is None
        and (
            not info.get("table_bytes") or 2 * info["table_bytes"] != info.get("master_table_bytes")
        )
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
