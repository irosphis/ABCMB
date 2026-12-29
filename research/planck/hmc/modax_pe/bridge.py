"""CPU background and GPU physical columns within a JAX-transformed objective.

A single pure host callback supplies all dynamic ABCMB inputs for one
batch. The static PyTree structure and all non-array leaves must stay
the same for every physical point. No data-dependent grid is cached.
"""

import jax
import jax.numpy as jnp
import numpy as np


def host_tree(compute, example, *, split=False, ahead=None, endpoint=False):
    """Pack leaves of each dtype into one buffer per callback crossing.

    compute must be pure and return only arrays and static PyTree
    metadata. Use the same input layout for the initial shape evaluation
    as for production. The output values of the example are discarded.
    """
    cpu = jax.devices("cpu")[0]

    def run(x):
        with jax.default_device(cpu):
            return compute(jax.device_put(x, cpu))

    template = jax.block_until_ready(run(example))
    leaves, tree = jax.tree.flatten(template)
    if not leaves or any(not isinstance(x, jax.Array) or x.devices() != {cpu} for x in leaves):
        raise TypeError("The background must return a CPU array tree")
    if not all(np.isfinite(np.asarray(x)).all() for x in leaves):
        raise ArithmeticError("Invalid background example")
    groups = {}
    offsets = []
    sizes = []
    for i, x in enumerate(leaves):
        dtype = x.dtype
        if dtype not in groups:
            groups[dtype] = []
            sizes.append(0)
        group = list(groups).index(dtype)
        groups[dtype].append(i)
        offsets.append((group, sizes[group], x.shape, x.dtype))
        sizes[group] += x.size
    structs = tuple(
        jax.ShapeDtypeStruct((size,), dtype) for size, dtype in zip(sizes, groups, strict=True)
    )
    expected = (example.shape, example.dtype)

    def callback(x):
        arrays, obj = jax.tree.flatten(run(x))
        if obj != tree:
            raise ValueError("The physical background tree changed")
        for a, (_, _, shape, dtype) in zip(arrays, offsets, strict=True):
            if a.shape != shape or a.dtype != dtype or a.devices() != {cpu}:
                raise ValueError("CPU background shape, dtype or placement changed")
        return tuple(
            np.concatenate([np.asarray(arrays[i]).ravel() for i in indices])
            for indices in groups.values()
        )

    def unpack(buffers):
        arrays = [
            buffers[k][start : start + int(np.prod(shape))].reshape(shape)
            for k, start, shape, _ in offsets
        ]
        return jax.tree.unflatten(tree, arrays)

    if ahead is not None and split:
        raise ValueError("Submit prefetched groups through one ordered callback")
    staged = ahead.bind(callback, structs, endpoint=endpoint) if ahead is not None else None

    def evaluate(x, *queue):
        if (x.shape, x.dtype) != expected:
            raise ValueError("Use the original batch and dtype")
        if queue:
            if (
                staged is None
                or len(queue) not in (3, 5, 6)
                or (
                    len(queue) == 6
                    and (endpoint or queue[5].shape != (2 * len(x), 6) or queue[5].dtype != x.dtype)
                )
                or (queue[0].shape, queue[0].dtype) != expected
            ):
                raise ValueError("Unexpected pending background layout")
            return unpack(staged(x, *queue))
        return unpack(jax.pure_callback(callback, structs, x, vmap_method="sequential"))

    # A CPU producer can run while the GPU processes another independent batch.
    return ((callback, unpack) if split else evaluate), dict(
        leaves=len(leaves),
        buffers=len(groups),
        bytes=int(sum(size * dtype.itemsize for size, dtype in zip(sizes, groups, strict=True))),
    )


def spectrum(joint, independent=True):
    """Expose the existing physical JVPs as a differentiable batched spectrum.

    joint recomputes spectra and derivatives at the actual input. The
    six-column product includes four evolution directions and two
    primordial ones. No unphysical basis of inputs to HyRex is needed.
    """

    @jax.custom_jvp
    def sky(parameters):
        return joint(parameters)[0]

    @sky.defjvp
    def rule(primals, tangents):
        (x,), (dx,) = primals, tangents
        c, columns = joint(x)
        if columns.shape != (x.shape[1], *c.shape) or c.shape[0] != x.shape[0]:
            raise ValueError("Expected a physical spectral Jacobian and independent rows")
        return c, jnp.einsum("db...,bd->b...", columns, dx)

    if independent:
        import modax

        return modax.by_forward_mode(sky, independent_rows=True)
    return sky


def evaluator(solver, example, *, operators=None):
    """Prepare a native CPU HyRex callback and the selected GPU evolution."""
    from boltzmann import stages

    _, (native, _, _) = stages(solver.model, map_recombination=True)
    background, metadata = host_tree(lambda x: native(x, True), example)
    if operators is None:
        if True not in solver.stages:
            solver.bind(True)
        operators = solver.stages[True]
    evolve, project = operators
    samples = solver.samples

    def joint(x, table, angular):
        z, dz, dp = background(x)
        pt, dpt, stats = evolve(z, dz)
        c, jac = project(table, z, dz, dp, pt, dpt, angular)
        valid = jnp.all((stats[..., 0] == 0) & (stats[..., 3] == samples), axis=-1)
        valid &= jnp.all(jnp.isfinite(c), axis=(1, 2))
        valid &= jnp.all(jnp.isfinite(jac), axis=(0, 2, 3))
        return (
            jnp.where(valid[:, None, None], c, jnp.nan),
            jnp.where(valid[None, :, None, None], jac, jnp.nan),
        )

    return joint, metadata
