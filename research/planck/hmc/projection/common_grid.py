"""Reuse FP64 radial functions across a wide batch with a separate lensing schedule.

This is a different discretization of the line of sight. A moving integral
remains at long wavelengths. Neither the perturbation history nor the
lensing potential uses the fixed reference distances.
"""

from dataclasses import asdict

import jax
import jax.numpy as jnp
import numpy as np

from . import channels, lens_map, long_waves, moving_angles, shared_sky, wave_sum
from .moving_angles import chunks
from .options import ANGLE_MAPS, BATCHED_ANGLES, COMPACT_ANGLES

# Only the potential uses the specified pair width in these variants.
BATCH = {key + "-batch": key for key in BATCHED_ANGLES}


def reduce_nodes(
    ss, cache, blocks, settings, fields, scales, native, params, *, product=None, high_wave=None
):
    """Accumulate the physical wave integral in two overlapping coordinate systems."""
    if (
        fields.dtype != jnp.float64
        or native.dtype != fields.dtype
        or not settings.reduce_waves
        or settings.wave_precision != "float64"
    ):
        raise ValueError("Require FP64 physical sources and a bounded wave reduction")
    if (
        native.ndim != 5
        or native.shape[:3] != (1, len(scales), 2)
        or native.shape[-2] > len(ss.lensing_ells_indices)
    ):
        raise ValueError("Require one native pair of T and E per cosmology")
    count = native.shape[-1]
    w = wave_sum.weights(ss, scales, None, params, None, count)
    if high_wave is None:
        high = shared_sky.apply(
            ss, cache, blocks, settings, fields[None], scales, None, quadrature=w, product=product
        )
    else:
        from .source_product import PRODUCTS

        if product is not PRODUCTS["separate32"]:
            raise ValueError("Time panels require the four FP32 source products")
        high = high_wave(cache, fields, scales, w)
    low = wave_sum.weights(ss, scales, None, params, None, count, tail=True)
    return wave_sum.add_native(high, native, low)[0]


def projector(ss, blocks, settings, low, angular, *, lens_width=2, high_wave=None):
    """Use a single transfer contraction across the batch and an independent angular map."""

    def project(cache, z, dz, dp, pt, dpt, context, small, *, product=None):
        if dz is not None or dp is not None or dpt is not None:
            raise ValueError("This endpoint only consumes FP64 primal histories")

        def source(t, b, p):
            coarse, chi, _ = channels.coarse(ss, t, b, p)
            return shared_sky.shift_time(coarse, chi, cache.chi, cache.measure, settings)

        fields, scales = jax.vmap(source)(pt, *z)
        if low is None:
            from .source_product import PRODUCTS

            if high_wave is None or product is not PRODUCTS["separate32"]:
                raise ValueError("Single-grid integration requires a complete FP32 transfer map")
            w = wave_sum.weights(ss, scales, None, z[1], None)
            nodes = high_wave(cache, fields, scales, w)[0]
        else:
            native = low(small, z, None, pt, None)
            nodes = reduce_nodes(
                ss,
                cache,
                blocks,
                settings,
                fields,
                scales,
                native,
                z[1],
                product=product,
                high_wave=high_wave,
            )

        def lens(q):
            return angular(context, q, None)[0]

        spectra = (nodes, pt, *z)
        if lens_width is None:
            return lens(spectra), None
        return chunks(lens, lens_width, spectra), None

    return project


def storage_info(cache, single_tables):
    """Account for resident tables separately from transient FP64 master tiles."""
    expected = jnp.float32 if single_tables else jnp.float64
    if not cache.tables or any(t.dtype != expected or not t.size for t in cache.tables):
        raise ValueError("Radial tile storage disagrees with the requested precision")
    return dict(
        table_bytes=sum(t.nbytes for t in cache.tables),
        master_table_bytes=sum(t.size * 8 for t in cache.tables),
        largest_master_tile_bytes=max(t.size * 8 for t in cache.tables),
        build_storage="cast per tile" if single_tables else "double",
        storage=str(cache.tables[0].dtype),
    )


def build(ss, geometry, chi, measure, *, method="combined", **settings):
    """One angular operator on the shared quadrature."""
    calls, arrays, info = build_many(ss, geometry, chi, measure, methods=(method,), **settings)
    del info["methods"]
    return calls[method], arrays, dict(info, method=method)


def build_many(
    ss,
    geometry,
    chi,
    measure,
    *,
    methods,
    lens_width=2,
    order=6,
    radials=3,
    long_count=128,
    context=None,
    single_tables=False,
    project_time=False,
    residual=False,
):
    """Bind compatible angular operators to one physical grid and one set of radial tables."""
    methods = tuple(methods)
    angular = tuple(BATCH.get(tag, tag) for tag in methods)
    if not methods or len(set(methods)) != len(methods) or set(angular) - set(ANGLE_MAPS):
        raise ValueError("Require distinct angular methods")
    if residual:
        from .angular import CorrectionGeometry

        if (
            methods != ("offset-batch",)
            or context is None
            or not isinstance(context[0], CorrectionGeometry)
        ):
            raise ValueError("Provide the residual geometry and the batched offset transform")
    compact = angular[0] in COMPACT_ANGLES
    if any((tag in COMPACT_ANGLES) != compact for tag in angular):
        raise ValueError("Angular operators must use the same lensing geometry")
    if chi.shape != measure.shape or chi.ndim != 1 or not np.all(np.diff(np.asarray(chi)) < 0):
        raise ValueError("Require decreasing reference distances and their quadrature weights")
    settings = shared_sky.Schedule(radials=radials, bounded=True, reduce_waves=True, order=order)
    high_wave = None
    if project_time:
        from . import time_panels

        if not single_tables or order != 6 or radials != 3 or long_count != 128:
            raise ValueError("Use the pinned three-family FP32 optical grid")
        blocks, cache, storage, high_wave = time_panels.builder(ss, chi, measure, settings)
    else:
        blocks, cache = shared_sky.build(
            ss, chi, measure, settings, dtype=jnp.float64, store_single=single_tables
        )
        storage = storage_info(cache, single_tables)
    auxiliary, low = long_waves.make(ss, cache.chi, settings, width=long_count)
    if context is None:
        context = (geometry, lens_map.build(ss, compact=compact))
    calls = {
        tag: projector(
            ss,
            blocks,
            settings,
            low,
            moving_angles.build(
                ss,
                BATCH.get(tag, tag),
                False,
                nodes=True,
                sweep_width=lens_width if tag in BATCH else None,
                residual=residual,
            ),
            lens_width=None if tag in BATCH else lens_width,
            high_wave=high_wave,
        )
        for tag in methods
    }
    info = dict(
        schedule=asdict(settings),
        methods=methods,
        lens_width=lens_width,
        long_count=long_count,
        tiles=blocks,
        **storage,
        coordinate_system="rescaled and moving",
    )
    return calls, (cache, context, auxiliary), info
