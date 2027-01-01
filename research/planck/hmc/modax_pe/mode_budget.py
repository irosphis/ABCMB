"""Compare ABCMB KSets at two budgets, with the same background and angular tables."""

from functools import partial
from pathlib import Path
import hashlib

import jax
import jax.numpy as jnp
import numpy as np

from . import pipeline, source_control, growth_guard
from .endpoint_plan import EVOLUTION_SIZES, FIVE_FIELD
from .measure import digest


DESIGN = Path(__file__).with_name("lcdm148.json")
SIZES = EVOLUTION_SIZES
# The 25-field guarded response belongs to the live sensitivity experiment.
# The corresponding frozen-bank sampler uses the five-field observer.
RECORD_SIZES = {**SIZES, "guarded164": 164}
COUNTS = {200: (45, 40, 40, 35, 28), 164: (33, 28, 28, 35, 28)}


def methods(controller):
    if controller != "weighted" or controller not in source_control.NAMES:
        raise ValueError("Compare one proposed error controller with the nominal one")
    return {rule + str(n): (rule, n) for rule in ("nominal", controller) for n in COUNTS}


def physical_record(name, model):
    """Freeze the physical wave grid and the error weights with the chain."""
    n = RECORD_SIZES[name]
    k = np.asarray(model.PE.k_axis_perturbations)
    if (
        k.shape != (n,)
        or model.SS.n_k_cmb != n - 16
        or tuple(g.n for g in model.SS.ksets.ksets) != COUNTS[n]
        or model.SS.k_node_matrix.shape != (2496, n - 16)
    ):
        raise ValueError("Unexpected mode layout for the sampled target")
    result = dict(
        name=name,
        controller="weighted",
        modes=n,
        cmb=n - 16,
        source_control=source_control.record(),
        waves=digest(k),
        interpolation=digest(model.SS.k_node_matrix),
        counts=list(COUNTS[n]),
    )
    if name in ("combined164", "guarded164"):
        result.update(controller="guarded", guard=growth_guard.settings())
    if name in FIVE_FIELD or name == "guarded164":
        result["history_fields"] = 5 if name in FIVE_FIELD else 25
    return result


def check_physical(record):
    name = record["name"]
    n = RECORD_SIZES.get(name)
    guarded = name in ("combined164", "guarded164")
    width = 5 if name in FIVE_FIELD else (25 if guarded else None)
    if (
        n is None
        or record["controller"] != ("guarded" if guarded else "weighted")
        or record.get("guard") != (growth_guard.settings() if guarded else None)
        or record.get("history_fields") != width
        or record["modes"] != n
        or record["cmb"] != n - 16
        or record["counts"] != list(COUNTS[n])
        or record["source_control"] != source_control.record()
        or len(record["waves"]) != 64
        or len(record["interpolation"]) != 64
    ):
        raise ValueError("Unexpected physical mode budget or error controller")
    return name


def check_grids(full, short):
    """Only the first three CMB panels may change. Retain all matter modes."""
    rows = {}
    for n, model in ((200, full), (164, short)):
        ss = model.SS
        k = np.asarray(model.PE.k_axis_perturbations)
        counts = [p.n for p in ss.ksets.ksets]
        if (
            tuple(counts) != COUNTS[n]
            or ss.n_k_cmb != n - 16
            or ss.k_node_matrix.shape != (2496, n - 16)
            or k.shape != (n,)
            or np.any(np.diff(k) <= 0)
        ):
            raise ValueError("Changed KSet layout")
        rows[str(n)] = dict(
            counts=counts,
            cmb=ss.n_k_cmb,
            k_min=float(k[0]),
            k_max_cmb=float(k[n - 17]),
            k_max=float(k[-1]),
            waves=digest(k),
            interpolation=digest(ss.k_node_matrix),
        )
    np.testing.assert_array_equal(
        full.PE.k_axis_perturbations[122:], short.PE.k_axis_perturbations[86:]
    )
    np.testing.assert_array_equal(full.SS.k_axis_transfer, short.SS.k_axis_transfer)
    np.testing.assert_array_equal(full.SS.lensing_ells_indices, short.SS.lensing_ells_indices)
    np.testing.assert_array_equal(
        full.SS.k_node_matrix[384:, 122:], short.SS.k_node_matrix[384:, 86:]
    )
    return rows


def build(solver, unpack, score, rows, geometry, log, controller):
    """Bind a second static encoder. Reuse the banded rays and thermal buffers."""
    from boltzmann import prepare
    from research.planck.hmc.operator.device.coefficients import Grid
    from research.planck.hmc.operator.device.stages import interfaces
    from projection import common_grid, compact_projector, lens_map, ray_bands, shared_sky
    from projection.multipoles import basis, matrix, replace
    from projection.source_product import PRODUCTS
    from .primary_replay import score_map

    alt = prepare(
        jnp.asarray(rows[:2, :6]),
        grid="sparse",
        node_design=DESIGN,
        implicit_jvp="shared",
        indexed_saves=True,
        compact_history=True,
        row_major=True,
        external_ode=True,
    )
    grids = check_grids(solver.model, alt)
    ss = alt.SS
    encode, decode = interfaces(alt.PE, Grid())
    prep = pipeline.prepare_pairs(unpack, encode)
    cache, optics, aux = geometry
    spec = shared_sky.Schedule(**log["schedule"])
    blocks = shared_sky.layout(ss, cache.chi, spec)
    if [(a, b, l) for a, b, _, _, l in blocks] != [(a, b, l) for a, b, _, _, l in log["tiles"]]:
        raise ValueError("Cannot share radial geometry after changing the transfer grid")
    rule = log["time_projection"]
    clock = rule["clock"]
    ranges = rule["ranges"]
    panels = jax.tree.map(jnp.asarray, ray_bands.plan(clock["late_index"]))
    high = ray_bands.operator(ss, blocks, ranges, spec, panels, unroll=False)
    raw = common_grid.projector(
        ss,
        blocks,
        spec,
        None,
        compact_projector.angles(ss, "local"),
        lens_width=None,
        high_wave=high,
    )
    matrix5 = matrix(*basis(ss), degree=5, dl=False)
    if digest(matrix5) != log["quintic_sha256"]:
        raise ValueError("Changed primary interpolation")
    alternate = replace((optics[0], lens_map.build(ss, compact=True)), matrix5)
    call = score_map(
        pipeline.projection(decode, partial(raw, product=PRODUCTS["separate32"]), len(rows)), score
    )
    log["mode_budget"] = dict(
        controller=controller,
        modes=grids,
        small_tiles=blocks,
        order=list(methods(controller)),
        design_sha256=hashlib.sha256(DESIGN.read_bytes()).hexdigest(),
    )
    return (
        np.asarray(alt.PE.k_axis_perturbations),
        prep,
        (call, jax.block_until_ready((cache, alternate, aux))),
    )


def check(record):
    from projection import ray_bands

    plan = record["mode_budget"]
    systems = methods(plan["controller"])
    rule = record["time_projection"]
    if (
        plan["order"] != list(systems)
        or plan["design_sha256"] != hashlib.sha256(DESIGN.read_bytes()).hexdigest()
        or [(a, b, l) for a, b, _, _, l in plan["small_tiles"]]
        != [(a, b, l) for a, b, _, _, l in record["tiles"]]
        or record["controller_methods"] != list(systems)
    ):
        raise ValueError("Inconsistent mode experiment")
    other = ray_bands.metadata(plan["small_tiles"], rule["ranges"], rule["clock"], cmb=148)
    if any(record[k] != v for k, v in other.items()):
        raise ValueError("Changed common radial table")
    for n, counts in COUNTS.items():
        m = plan["modes"][str(n)]
        if (
            m["counts"] != list(counts)
            or m["cmb"] != n - 16
            or len(m["waves"]) != 64
            or len(m["interpolation"]) != 64
        ):
            raise ValueError("Recorded mode count or digest changed")
    return systems
