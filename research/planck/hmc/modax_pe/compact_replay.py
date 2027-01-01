"""Paired optical measurements with identical physical perturbations and sky inputs."""

from functools import partial

import jax

from projection import common_grid, compact_lens, compact_projector, lens_map
from projection.multipoles import basis, matrix, replace
from projection.source_product import PRODUCTS

from . import pipeline
from .measure import digest
from .primary_replay import score_map

METHODS = ("time224", *compact_projector.OPTIONS)


def layouts(solver, decode, score, chi, measure, n):
    ss = solver.model.SS
    quintic = matrix(*basis(ss), degree=5, dl=False)
    optics = replace((solver.angular, lens_map.build(ss, compact=True)), quintic)
    control, geometry, info = common_grid.build(
        ss,
        solver.angular,
        chi,
        measure,
        method="offset-batch",
        lens_width=2,
        radials=3,
        single_tables=True,
        context=optics,
        project_time=True,
    )
    cache, (_, maps), aux = geometry
    small = compact_lens.build()
    candidate = (cache, (small, maps), aux)
    profile = compact_projector.metadata()
    if small.table.nbytes != profile["table_bytes"]:
        raise ValueError("Unexpected Wigner table size")
    project = {}
    for key in METHODS:
        raw = control if key == "time224" else compact_projector.make(ss, cache, info, key)
        call = partial(raw, product=PRODUCTS["separate32"])
        f = score_map(pipeline.projection(decode, call, n), score)
        project[key] = f, geometry if key == "time224" else candidate
    jax.block_until_ready((geometry, small))
    info.update(
        quintic_sha256=digest(quintic),
        compact_methods=list(METHODS),
        compact_lensing=profile,
        control_wigner_bytes=solver.angular[0].nbytes,
    )
    return project, info, cache.chi[0]


RAY_METHODS = ("local", "uniform", "guard", "band")


def ray_layouts(solver, decode, score, chi, measure, n, clock):
    """Separate the common low-wave quadrature from the k/time/ell mask."""
    ss = solver.model.SS
    quintic = matrix(*basis(ss), degree=5, dl=False)
    lens = lens_map.build(ss, compact=True)
    optics = replace((compact_lens.build(), lens), quintic)
    from projection import time_panels, shared_sky
    from dataclasses import asdict

    spec = shared_sky.Schedule(radials=3, bounded=True, reduce_waves=True, order=6)
    blocks, wide, info, _ = time_panels.builder(ss, chi, measure, spec)
    info.update(tiles=blocks, schedule=asdict(spec), long_count=128)
    bind, narrow, aux, cropped = compact_projector.band_layout(ss, chi, measure, clock, native=True)
    if cropped["tiles"] != blocks:
        raise ValueError("Changed wave tiles across the two optical supports")
    calls = (
        compact_projector.make(ss, wide, info, "local"),
        compact_projector.make(ss, wide, info, "local", native=False),
        bind(True),
        bind(False),
    )
    project = {}
    for i, (key, raw) in enumerate(zip(RAY_METHODS, calls, strict=True)):
        call = partial(raw, product=PRODUCTS["separate32"])
        geometry = (wide if i < 2 else narrow, optics, aux if i % 2 == 0 else ())
        project[key] = score_map(pipeline.projection(decode, call, n), score), geometry
    jax.block_until_ready((wide, narrow, optics, aux))
    info.update(
        ray_methods=list(RAY_METHODS),
        band_layout=cropped,
        quintic_sha256=digest(quintic),
        compact_lensing=compact_projector.metadata(),
    )
    return project, info, wide.chi[0]


def controller_layouts(solver, decode, score, chi, measure, n, clock, *, growth=False):
    """One compiled sky map and four physical evolution rules on identical inputs."""
    from . import source_control

    ss = solver.model.SS
    quintic = matrix(*basis(ss), degree=5, dl=False)
    lens = lens_map.build(ss, compact=True)
    optics = replace((compact_lens.build(), lens), quintic)
    bind, cache, aux, info = compact_projector.band_layout(ss, chi, measure, clock, native=False)
    f = partial(bind(False), product=PRODUCTS["separate32"])
    call = score_map(pipeline.projection(decode, f, n), score)
    geometry = jax.block_until_ready((cache, optics, aux))
    info.update(
        controller_methods=list(source_control.NAMES),
        controller=source_control.record(),
        quintic_sha256=digest(quintic),
        compact_lensing=compact_projector.metadata(),
    )
    if growth:
        from .growth_replay import project

        return project(solver.model, decode, f, n, score, geometry, info), info, cache.chi[0]
    return {k: (call, geometry) for k in source_control.NAMES}, info, cache.chi[0]
