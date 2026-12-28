"""Evaluate ABCMB's conformal-time table once per cosmology with a modax Block.

This experimental producer is separate from the common-input benchmark.
It preserves the analytic early branch, the original 10,000 knots and
the ABCMB Hermite slopes. HyRex and post-recombination quantities are
evaluated with the resulting background before building any readers.
"""

from functools import lru_cache

import jax
import jax.numpy as jnp
import modax
import numpy as np

from .clock import START, conformal


@lru_cache(None)
def producer(rtol=1.0e-11):
    grid = np.linspace(-33.0, 0.0, 10000)
    threshold = int(np.searchsorted(grid, START, side="right"))
    ts = np.concatenate(([START], grid[threshold:]))
    early = np.exp(grid[:threshold] - START)
    block = modax.Block(conformal, method=modax.Tsit5())

    def run(p):
        ((history, stats),) = modax.solve(
            [block],
            (p[:, 5:6],),
            jnp.asarray(ts),
            p,
            first_step=1.0e-5,
            rtol=rtol,
            atol=rtol * 0.01,
            max_steps=4096,
            return_stats=True,
            sens_error_control=False,
        )
        values = jnp.concatenate([p[:, 5:6] * jnp.asarray(early), history[:, 1:, 0]], axis=-1)
        valid = (stats["loop_steps"] < 4096) & (stats["accepted_steps"] > 0)
        valid &= jnp.isfinite(values).all(-1) & (jnp.diff(values, axis=-1) > 0.0).all(-1)
        return jnp.where(valid[:, None], values, jnp.nan), stats["loop_steps"]

    return run


def all_columns(coefficients, rtol=1.0e-11):
    """Joint time table and sensitivities with one producer per physical row."""
    if coefficients.ndim != 3 or coefficients.shape[-1] != 6:
        raise ValueError("Expected a stack of physical Friedmann rows")
    run = producer(rtol)
    if coefficients.shape[0] == 1:
        values, steps = run(coefficients[0])
        return values[None], steps

    def along(d):
        (value, steps), (tangent, _) = jax.jvp(run, (coefficients[0],), (d,))
        return value, steps, tangent

    val, steps, dots = jax.vmap(along, out_axes=(None, None, 0))(coefficients[1:])
    return jnp.concatenate((val[None], dots)), steps


def today(table, slopes):
    """Use ABCMB's Hermite endpoint convention, including its interior clip."""
    from abcmb.utils.interpolators import fast_interp_hermite

    if table.shape != slopes.shape or table.shape[-1] != 10000:
        raise ValueError("Expected ABCMB's 10,000 conformal-time knots and slopes")

    def one(values, derivative):
        return fast_interp_hermite(0.0, -33.0, 0.0, values, derivative)

    return jax.vmap(one)(table, slopes)


def replace_pre(model, params, table):
    """Substitute the new clock before HyRex and visibility assembly.

    The original pre-recombination stage is pure. Its previous clock
    outputs are unused and can be eliminated by the enclosing compiler.
    Its independent H, T, nH and d tau / d ln a are preserved.
    """
    import equinox as eqx

    pre = model._get_BG_pre_recomb_vmapped(params)
    if pre.tau_tab.shape != table.shape or table.shape[-1] != 10000:
        raise ValueError("Unexpected pre-recombination time grid")
    return eqx.tree_at(lambda x: (x.tau_tab, x.tau0), pre, (table, today(table, pre.dtau_tab)))


def post(model, params, tangent, table):
    """Assemble the standard ABCMB CPU background and its optional columns."""
    import equinox as eqx
    from abcmb.model_helpers import _recomb_mapped, _to_float
    from abcmb.utils.batching import jvp_stage

    diff = tangent is not None
    if model.PE.jac_structure is None:
        raise ValueError("Prepare the ABCMB model before computing the background")
    pre, dpre = jvp_stage(
        eqx.Partial(replace_pre, model), (params, table[0]), (tangent, table[1:]) if diff else None
    )
    rec, drec = jvp_stage(
        eqx.Partial(_recomb_mapped, model.RecModel),
        (pre.recomb_inputs, params),
        (dpre.recomb_inputs, tangent) if diff else None,
    )
    if not diff:
        rec = _to_float(rec)
    return jvp_stage(
        model._get_BG_vmapped, (params, pre, rec), (tangent, dpre, drec) if diff else None
    )
