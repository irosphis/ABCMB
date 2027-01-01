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
