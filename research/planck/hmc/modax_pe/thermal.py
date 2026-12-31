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


def delayed(model, params, tangent, *, integral_order=0, tau_only=False, parallel=False):
    """Carry three columns through expansion and HyRex, then restore all four.

    The two early functions receive a dictionary without tau_reion, so an explicit
    new use of that field cannot be silently differentiated as a constant.
    """
    if parallel:
        from abcmb.model_helpers import _recomb_vmapped as recombine
    else:
        from abcmb.model_helpers import _recomb_mapped as recombine

    p, dp, valid = inputs(params, tangent)
    if integral_order:
        from .cell_integrals import stages

        first, last = stages(model, integral_order)
    else:
        first, last = model._get_BG_pre_recomb_vmapped, model._get_BG_vmapped
    if tau_only:
        # Only a late optical-depth seed reaches this physical kick.
        # Compute actual pre-reionization histories, without their JVPs.
        pre = first(p)
        rec = recombine(model.RecModel, pre.recomb_inputs, p)

        def reionize(x):
            return last(x, pre, rec)

        tau = jax.tree.map(lambda a: a[3:], tangent)
        bg, dbg = jvp_stage(reionize, (params,), (tau,))
    else:
        pre, dpre = jvp_stage(first, (p,), (dp,))
        rec, drec = jvp_stage(
            eqx.Partial(recombine, model.RecModel),
            (pre.recomb_inputs, p),
            (dpre.recomb_inputs, dp),
        )
        full = pad_directions((dpre, drec), EARLY)
        bg, dbg = jvp_stage(last, (params, pre, rec), (tangent, *full))

    # A new indirect dependence invalidates this specialization. Pass nonfinite
    # tangents to the regular trajectory checks, never return a plausible zero.
    def guard(a):
        if not jnp.issubdtype(a.dtype, jnp.inexact):
            return a
        return jnp.where(valid, a, jnp.nan)

    return bg, jax.tree.map(guard, dbg)


def matched(native, delayed, y, log):
    """Validate packed backgrounds and alternate timing order before device execution."""
    import time

    out, times = {}, {}
    keys = ("native", "late")
    for key in keys if len(log) % 2 == 0 else keys[::-1]:
        start = time.perf_counter()
        out[key] = (native if key == "native" else delayed)(y)
        times[key] = time.perf_counter() - start
    largest = 0.0
    for src, dst in zip(out["native"], out["late"], strict=True):
        if src.shape != dst.shape or src.dtype != dst.dtype:
            raise ValueError("Background layout changed")
        if not np.issubdtype(src.dtype, np.inexact):
            np.testing.assert_array_equal(src, dst)
            continue
        if not np.all(np.isfinite(src)) or not np.all(np.isfinite(dst)):
            raise ArithmeticError("Nonfinite thermal data")
        largest = max(largest, float(np.max(abs(src - dst) / (1 + abs(src)), initial=0.0)))
    if largest > 1.0e-9:
        raise ArithmeticError(f"Background disagreement {largest}")
    log.append(dict(timing=times, max_scaled_delta=largest))
    return out["late"]
