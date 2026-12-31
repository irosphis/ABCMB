"""Four optical contractions of exactly the same SSS perturbation history."""

from functools import partial

import jax
import jax.numpy as jnp

from projection import (
    angular,
    common_grid,
    long_waves,
    moving_angles,
    shared_sky,
    source_product,
    time_panels,
)

from . import pipeline
from .common_value import residual_context
from .measure import digest
from .primary_replay import channel_layouts, score_map

METHODS = ("separate32", "time224", "residual", "window")
FRACTION = 0.125


def residual_layouts(solver, decode, score, chi, measure, n):
    """Change only the time integral, angular identity and angular range, in that order."""
    ss = solver.model.SS
    plain, info, chi0 = channel_layouts(solver, decode, score, chi, measure, n)
    full, (geometry, lens), auxiliary = plain["separate32"][1]
    # The CPU schedule shares one eight-lane thermal map per worker.
    # Every optical branch starts with the same read-only Wigner and radial axes.
    project = {"separate32": plain["separate32"]}
    blocks = info["tiles"]
    spec = shared_sky.Schedule(**info["schedule"])
    plan = jax.tree.map(jnp.asarray, time_panels.plan())
    compact = time_panels.recompress(full, blocks, plan)
    rule = time_panels.metadata(blocks)
    if sum(q.nbytes for q in jax.tree.leaves(compact.tables)) != rule["table_bytes"]:
        raise ValueError("Panel layout changed")
    high = time_panels.operator(ss, blocks, spec)

    def apply(cache, fields, scales, weights):
        return high(cache, plan, fields, scales, weights)

    _, low = long_waves.make(ss, compact.chi, spec, width=info["long_count"])
    narrow, _ = residual_context(ss, geometry, FRACTION, "offset-batch")
    axes = (geometry, angular.CorrectionGeometry(*geometry), narrow)
    for key, geom in zip(METHODS[1:], axes, strict=True):
        angle = moving_angles.build(
            ss, "offset", False, nodes=True, sweep_width=2, residual=key != "time224"
        )
        raw = common_grid.projector(ss, blocks, spec, low, angle, lens_width=None, high_wave=apply)
        call = partial(raw, product=source_product.PRODUCTS["separate32"])
        cached = (compact, (geom, lens), auxiliary)
        project[key] = score_map(pipeline.projection(decode, call, n), score), cached
    jax.block_until_ready((compact, narrow))
    info.pop("channel_products")
    info.update(
        residual_methods=list(METHODS),
        residual_fraction=FRACTION,
        angular_bytes=[a[0].nbytes for a in (geometry, narrow)],
        angular_weights_sha256=[digest(a[1]) for a in (geometry, narrow)],
        projected=rule,
    )
    return project, info, chi0
