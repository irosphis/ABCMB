"""Limit live optical workspaces while integrating several physical chains together."""

from concurrent.futures import ThreadPoolExecutor
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from projection.options import ANGLE_MAPS, COMPACT_ANGLES

from .bridge import host_tree
from .endpoint_plan import SPLINE_SKIES

PAIRED_SKIES = ("paired", "packed", "inverse", "ordered", "crossing", "medium", "short", "spin")
ANGLE_SKIES = tuple("ordered-" + tag for tag in ANGLE_MAPS) + tuple(
    key for key in SPLINE_SKIES if key.startswith("spin-")
)
FULL_SKIES = ("native", "linear", *PAIRED_SKIES, *ANGLE_SKIES)


def angle_method(variant):
    if variant not in FULL_SKIES:
        raise ValueError("Unknown moving sky")
    return variant.partition("-")[2] or None


def paired_background(native, example, *, dual=True, split=False, workers=1, ahead=None):
    """One callback per drift. Run independent pairs on a bounded number of CPU workers."""
    if type(workers) is not int or workers < 1:
        raise ValueError("Use a positive CPU worker count")
    if example.ndim != 2 or example.shape[1] != 6 or not len(example) or len(example) % 2:
        raise ValueError("Supply one or more pairs of six-dimensional cosmologies")

    @jax.jit
    def stack(*pairs):
        return jax.tree.map(lambda *a: jnp.stack(a), *pairs)

    def produce(x):
        # Preserve the compiled two-row thermal history. A surrounding CPU
        # scan can change the rounding of the background and its derivatives.
        pairs = x.reshape(-1, 2, 6)
        if workers == 1 or len(pairs) == 1:
            return stack(*(native(pair, dual) for pair in pairs))

        # JAX device contexts are thread-local. Each task must select the
        # CPU explicitly even when called from a GPU pure_callback.
        def run(pair):
            with jax.default_device(jax.devices("cpu")[0]):
                return jax.block_until_ready(native(pair, dual))

        # map preserves the chain order. Bounding this pool to one call
        # gives workers a definite lifetime even after a failed callback.
        with ThreadPoolExecutor(min(workers, len(pairs))) as pool:
            return stack(*pool.map(run, tuple(pairs)))

    return host_tree(produce, example, split=split, ahead=ahead, endpoint=not dual)


def pack(x):
    """Combine the pair and row axes, retaining the leading direction axis."""
    if x.ndim < 3 or x.shape[2] != 2:
        raise ValueError("Expected pairs of rows with a separate column axis")
    return x.swapaxes(0, 1).reshape(x.shape[1], -1, *x.shape[3:])


def chunks(background, encode, evolve, decode, project, samples):
    """Keep pairs for the projector. No trajectory is truncated or interpolated here."""

    def joint(x, table, angular):
        z, dz, dp = background(x)
        prepared = jax.lax.map(lambda args: encode(*args), (z, dz))
        packed = tuple(map(pack, prepared))
        history, stats, _ = evolve(*packed)
        if history.shape[:2] != (5, len(x)) or stats.shape[:2] != history.shape[1:3]:
            raise ValueError("The solved modes must match the full batch")

        def one(data):
            start, times, base, dots, params = data
            pair = jax.lax.dynamic_slice_in_dim(history, start, 2, axis=1)
            pt, dpt = decode(pair, times, base, dots)
            return project(table, base, dots, params, pt, dpt, angular)

        c, jac = jax.lax.map(one, (jnp.arange(0, len(x), 2), prepared[-1], z, dz, dp))
        c = c.reshape(len(x), *c.shape[2:])
        jac = pack(jac)
        valid = jnp.all((stats[..., 0] == 0) & (stats[..., 3] == samples), axis=-1)
        valid &= jnp.all(jnp.isfinite(c), axis=(1, 2))
        valid &= jnp.all(jnp.isfinite(jac), axis=(0, 2, 3))
        return (
            jnp.where(valid[:, None, None], c, jnp.nan),
            jnp.where(valid[None, :, None, None], jac, jnp.nan),
        )

    return joint


def full_inputs(solver, variant):
    """Build one set of full-angle FP64 arrays for a moving-grid trajectory or endpoint."""
    from projection import lens_map
    from projection.local import initial_values
    from projection.options import Projection

    if variant not in FULL_SKIES or solver.projection != Projection():
        raise ValueError("Require an unmodified full-angle FP64 geometry")
    compact = angle_method(variant) in COMPACT_ANGLES
    variant = variant.partition("-")[0]
    table, angular = solver.table, solver.angular
    if variant != "native":
        maps = (
            lens_map.build(solver.model.SS, compact=True)
            if compact
            else lens_map.build(solver.model.SS)
        )
        angular = (angular, maps)
    if variant in PAIRED_SKIES:
        radial = variant + "64"
        coefficients = jax.device_put(initial_values(table[0], radial), solver.gpu)
        return (*table, coefficients), angular, Projection(radial=radial)
    return table, angular, solver.projection


def moving_projector(ss, dual, *, radial=None, factored=False, response=False, angle=None):
    """Share the same panel algebra between direct gradients and split proposals."""
    from projection import angular, channels, lens_map
    from projection.radial import projector

    kwargs = dict(source=channels.source(ss), lensing=lens_map.from_nodes) if factored else {}
    if angle is not None:
        from projection.moving_angles import build as optics

        if not factored:
            raise ValueError("A separated angular map requires linear lens inputs")
        return projector(
            ss, dual, radial, "full", source=channels.source(ss), optical=optics(ss, angle, dual)
        )
    if response:
        if not dual:
            raise ValueError("An angular response requires a differentiated projector")
        kwargs["lensing"] = partial(kwargs.get("lensing", angular.from_nodes), response=True)
    return projector(ss, dual, radial, "full", **kwargs)


def build(solver, example, options, *, workers=1, variant="native", response=False):
    """A single physical discretization for the initial metric and every subsequent drift."""
    from research.planck.hmc.operator.device.coefficients import Grid
    from research.planck.hmc.operator.device.stages import interfaces

    from boltzmann import stages

    from .evolution import solve

    _, (native, _, _) = stages(solver.model, map_recombination=True)
    background, report = paired_background(native, example, workers=workers)
    pe = solver.model.PE
    encode, decode = interfaces(pe, Grid(options.rate))
    evolve = solve(np.asarray(pe.k_axis_perturbations), len(example), options)
    table, angular, projection = full_inputs(solver, variant)
    sky = moving_projector(
        solver.model.SS,
        True,
        radial=projection.radial,
        factored=variant != "native",
        response=response,
        angle=angle_method(variant),
    )
    context = jax.block_until_ready((table, angular))
    return (
        chunks(background, encode, evolve, decode, sky, solver.samples),
        report,
        context,
        projection,
    )
