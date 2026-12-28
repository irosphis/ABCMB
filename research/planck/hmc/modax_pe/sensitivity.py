"""Transpose only physical columns, with independent cosmologies on axis zero."""

import jax
import jax.numpy as jnp
import modax
from jax.custom_batching import custom_vmap


def _pack(x, dx):
    return jnp.concatenate((x[None], dx), axis=0)


def physical_solution(encode, integrate, *, single_width=1):
    """Return a function from rows of physical parameters to their histories.

    encode takes physical rows and returns the five primal input arrays
    without a column dimension. integrate consumes a leading dimension
    (primal, then forward columns) and returns the history in this layout.
    No horizontal dependence between cosmologies is allowed. An invalid
    integration must already be represented by NaNs in the history.
    """

    if single_width < 1:
        raise ValueError("Expected a positive specialization width")

    @custom_vmap
    def along(values, tangent):
        # custom_vmap traces this branch before applying the batching rule.
        # Modax loads its CUDA specialization at trace time. For a known
        # four-column reverse pass, use that same kernel for the single
        # direction trace so no extra one-column binary has to be built.
        def one(a, b):
            seed = jnp.broadcast_to(b, (single_width,) + b.shape)
            return _pack(a, seed)

        packed = jax.tree.map(one, values, tangent)
        h = integrate(*packed)
        return h[0], h[1]

    @along.def_vmap
    def batched(size, batched_inputs, values, tangent):
        fixed, active = batched_inputs
        if any(jax.tree.leaves(fixed)):
            raise ValueError("Batch cosmologies on axis zero before differentiating")

        def pack(x, d, mapped):
            return _pack(x, d if mapped else jnp.broadcast_to(d, (size,) + d.shape))

        h = integrate(*jax.tree.map(pack, values, tangent, active))
        return (h[0], h[1:]), (False, True)

    @jax.custom_jvp
    def history(*args):
        return integrate(*(x[None] for x in args))[0]

    @history.defjvp
    def rule(values, tangent):
        return along(values, tangent)

    def physical(parameters):
        return history(*encode(parameters))

    return modax.by_forward_mode(physical, independent_rows=True)
