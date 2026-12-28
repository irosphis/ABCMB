"""Pack ABCMB backgrounds for CUDA and reconstruct native perturbation tables."""

import jax
import jax.numpy as jnp

from abcmb.utils.batching import jvp_stage
from .coefficients import prepare_inputs
from .options import Evolution
from .source import validate


def interfaces(pe, grid):
    """Build the JAX stages bracketing the device kernel.

    The leading input column is the primal. Optional remaining columns
    are cosmological forward directions. The time grid moves with the
    cosmology in both the evolution and the output reader.
    """
    validate(pe)
    cols, reader = pe._table_layout()
    count = 103 if cols is None else len(cols)

    def inputs(bg, params):
        return jax.vmap(lambda b, p: prepare_inputs(pe, grid, b, p))(bg, params)

    @jax.jit
    def encode(z, dz):
        primal, tangent = jvp_stage(inputs, z, dz)
        if dz is None:
            return tuple(x[None] for x in primal)
        return tuple(jnp.concatenate((x[None], d), axis=0)
                     for x, d in zip(primal, tangent, strict=True))

    def read(history, times, bg, params):
        if history.shape[-1] != count:
            raise ValueError("Saved scalar moment layout does not match the reader")

        def one(states, lna, b, p):
            return reader.make_output_table(lna, states.transpose(2, 1, 0), (b, p),
                                            k=pe.k_axis_perturbations)
        return jax.vmap(one)(history, times, bg, params)

    @jax.jit
    def decode(history, times, z, dz):
        tangent = None if dz is None else (history[1:], times[1:], *dz)
        return jvp_stage(read, (history[0], times[0], *z), tangent)

    return encode, decode


def cuda_evolution(pe, grid, directions=4, warp=False, evolution=Evolution()):
    """Return a JIT-ready evolution stage with explicit batched sensitivities.

    Use the existing JAX background direction tree for derivatives. Status
    columns hold the error code, trial count, rejection count and saves.
    """
    from .binding import make_call

    encode, decode = interfaces(pe, grid)
    launch = make_call(pe, grid, directions, warp=warp, evolution=evolution)

    @jax.jit
    def run(z, dz):
        args = encode(z, dz)
        history, stats = launch(*args, pe.k_axis_perturbations)
        pt, dpt = decode(history, args[-1], z, dz)
        return pt, dpt, stats
    return run
