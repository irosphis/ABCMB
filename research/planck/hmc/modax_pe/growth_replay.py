"""Cross a growth-limited physical prefix with five-field dense observations."""

import jax
import jax.numpy as jnp

from . import growth_guard, mode_budget

# (time-step ceiling, physical observations inside the solver)
ARMS = {
    "weighted164": ("weighted", False),
    "guarded164": ("guarded", False),
    "direct164": ("weighted", True),
    "combined164": ("guarded", True),
}


def register(model, info):
    profile = mode_budget.physical_record("weighted164", model)
    info.update(
        controller_methods=list(ARMS),
        growth_replay=dict(
            profile=profile,
            guard=growth_guard.settings(),
            history_fields={k: 5 if direct else 25 for k, (_, direct) in ARMS.items()},
        ),
    )


def check(log):
    grid = log["common"]
    rule = grid["growth_replay"]
    profile = rule["profile"]
    if (
        mode_budget.check_physical(profile) != "weighted164"
        or log["wave_sha256"] != profile["waves"]
        or not log["refinement"].get("physical_sources")
        or log["refinement"].get("guard") != growth_guard.settings()
        or rule["guard"] != growth_guard.settings()
        or rule["history_fields"] != {k: 5 if d else 25 for k, (_, d) in ARMS.items()}
    ):
        raise ValueError("Growth replay requires the weighted grid and a tagged observer")
    return list(ARMS)


def project(model, decode, f, n, score, geometry, info):
    from . import pipeline, source_tiles
    from .primary_replay import score_map

    register(model, info)
    read5 = source_tiles.decoder(jnp.asarray(model.PE.k_axis_perturbations))
    compiled = {
        kind: score_map(pipeline.projection(reader, f, n), score)
        for kind, reader in ((False, decode), (True, read5))
    }
    return {name: (compiled[direct], geometry) for name, (_, direct) in ARMS.items()}


def engine(model, integrate):
    """Include preparation of the observation rows in the timed solve."""
    from .source_moments import constants

    @jax.jit
    def run(table, start, cut, initial, times, z):
        observer = constants(model.PE, model.SS, times, z)
        return integrate(table, start, cut, initial, times, source_weights=observer)

    return run
