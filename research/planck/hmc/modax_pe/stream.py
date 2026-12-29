"""Limit live optical workspaces while integrating several physical chains together."""

from concurrent.futures import ThreadPoolExecutor

import jax
import jax.numpy as jnp
import numpy as np

from .bridge import host_tree


def paired_background(native, example, *, dual=True, split=False, workers=1):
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

    return host_tree(produce, example, split=split)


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


def build(solver, example, options):
    """Use the same moving grids and full FP64 projector as the wide score comparison."""
    from boltzmann import stages
    from projection.radial import projector

    from research.planck.hmc.operator.device.coefficients import Grid
    from research.planck.hmc.operator.device.stages import interfaces

    from .evolution import solve

    _, (native, _, _) = stages(solver.model, map_recombination=True)
    background, report = paired_background(native, example)
    pe = solver.model.PE
    encode, decode = interfaces(pe, Grid(options.rate))
    evolve = solve(np.asarray(pe.k_axis_perturbations), len(example), options)
    projection = solver.projection
    sky = projector(solver.model.SS, True, projection.radial, projection.support)
    return chunks(background, encode, evolve, decode, sky, solver.samples), report
