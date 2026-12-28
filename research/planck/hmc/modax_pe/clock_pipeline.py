"""In-memory ABCMB parameter, shared clock and CPU recombination stages."""

import equinox as eqx
import jax
import jax.numpy as jnp
import modax
from abcmb.utils.batching import stack_batch

from boltzmann import physical

from .background import from_parameters
from .shared_clock import all_columns, post


def derive(model):
    """Construct six physical seeds, four of which enter the time evolution."""

    def parameters(rows):
        return stack_batch([model.add_derived_parameters(physical(x)) for x in rows], shard=False)[
            0
        ]

    @eqx.filter_jit
    def prepare(rows, diff):
        width = rows.shape[-1]
        if rows.ndim != 2 or width != 6:
            raise ValueError("Use batch-major six-parameter LCDM rows")
        if diff:
            basis = jnp.broadcast_to(jnp.eye(width)[:, None, :], (width, *rows.shape))
            p, dp = jax.vmap(lambda d: jax.jvp(parameters, (rows,), (d,)), out_axes=(None, 0))(
                basis
            )
            short = jax.tree.map(lambda x: x[:4], dp)
        else:
            p, dp, short = parameters(rows), None, None
        return p, short, dp, from_parameters(model.PE, p, short)

    return prepare


def stages(model, device):
    """Run one clock per row before assembling the native HyRex inputs.

    Keep derived parameters and HyRex on CPU. Transfer only the six scalar
    clock coefficients (and requested columns) to the modax device. Return
    its 10,000 knots to CPU for ABCMB and ship the assembled result once.
    The host implementation uses the same order to test both interfaces.
    """
    expected = "cuda" if device.platform == "gpu" else "cpu"
    if modax.target != expected or modax.precision != "double" or not jax.config.x64_enabled:
        raise ValueError("Use double precision and matching modax and JAX targets")
    cpu = jax.devices("cpu")[0]
    prepare = derive(model)
    integrate = jax.jit(all_columns)

    @eqx.filter_jit
    def assemble(p, short, dp, table):
        b, db = post(model, p, short, table)
        return (b, p), (db, short) if short is not None else None, dp

    def run(rows, diff):
        with jax.default_device(cpu):
            p, short, dp, coefficients = prepare(jax.device_put(rows, cpu), diff)
        with jax.default_device(device):
            t, steps = integrate(jax.device_put(coefficients, device))
        if t.devices() != {device} or t.shape != (5 if diff else 1, len(rows), 10000):
            raise RuntimeError("Missing shared clock or wrong device")
        with jax.default_device(cpu):
            result = assemble(p, short, dp, jax.device_put(t, cpu))
        if any(x.devices() != {cpu} for x in jax.tree.leaves(result) if eqx.is_array(x)):
            raise RuntimeError("HyRex must stay on CPU")
        return jax.device_put(result, device), steps

    return run
