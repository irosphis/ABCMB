"""Allow the optical depth seed to enter at reionization in the scalar LCDM CPU path."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from abcmb.utils.batching import jvp_stage, pad_directions

EARLY = np.array([True, True, True, False])


def inputs(p, dots):
    """Remove tau_reion from both inputs, guarding against indirect dependence."""
    if "tau_reion" not in p or set(p) != set(dots) or any(d.shape[0] != 4 for d in dots.values()):
        raise ValueError("Require four physical directions with optical depth last")
    short = {k: v for k, v in p.items() if k != "tau_reion"}
    inactive = jnp.all(jnp.stack([jnp.all(dots[k][3] == 0) for k in short]))
    return short, {k: dots[k][:3] for k in short}, inactive


def delayed(model, params, tangent):
    """Carry three columns through expansion and HyRex, then restore all four.

    The two early functions receive a dictionary without tau_reion, so an explicit
    new use of that field cannot be silently differentiated as a constant.
    """
    from abcmb.model_helpers import _recomb_mapped

    p, dp, valid = inputs(params, tangent)
    pre, dpre = jvp_stage(model._get_BG_pre_recomb_vmapped, (p,), (dp,))
    rec, drec = jvp_stage(
        eqx.Partial(_recomb_mapped, model.RecModel),
        (pre.recomb_inputs, p),
        (dpre.recomb_inputs, dp),
    )
    full = pad_directions((dpre, drec), EARLY)
    bg, dbg = jvp_stage(model._get_BG_vmapped, (params, pre, rec), (tangent, *full))

    # A new indirect dependence invalidates this specialization. Pass nonfinite
    # tangents to the regular trajectory checks, never return a plausible zero.
    def guard(a):
        if not jnp.issubdtype(a.dtype, jnp.inexact):
            return a
        return jnp.where(valid, a, jnp.nan)

    return bg, jax.tree.map(guard, dbg)
