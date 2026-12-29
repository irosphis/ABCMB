"""Endpoint kicks with a fixed physical response and one fresh FP64 solve.

Only the spectral pullback in the proposal uses the fixed pilot. Every score
is evaluated on a directly integrated sky at the proposed parameters.
"""

import jax
import jax.numpy as jnp
from blackjax.mcmc.integrators import IntegratorState
from foreground import FIXED
from score import make_force

from .kick_groups import rotate_core
from .split_hmc import physical_pullback


def pilot_response(jac):
    """Average physical (unwhitened) spectral columns once, before sampling."""
    if jac.ndim != 4 or jac.shape[0] != 6 or jac.shape[1] < 2:
        raise ValueError("Require all six spectral responses at multiple pilot points")
    return jax.lax.stop_gradient(jnp.mean(jac, axis=1))


def fixed_pullback(decode, score, lowe=None):
    """Keep the score, transform, Jacobian and foreground terms position dependent."""
    evaluate = make_force(score, lowe)

    def kick(z, root, sky, template):
        if sky.ndim != 3 or sky.shape[0] != z.shape[0] or template.shape != (6, *sky.shape[1:]):
            raise ValueError("Supply a fixed response per physical cosmology coordinate")
        rows, ld, backward = physical_pullback(z, root, decode)
        parts, gx, gc = evaluate(rows, sky)
        spectral = jnp.einsum("dij,bij->bd", template, gc, precision="highest")
        force = backward(gx.at[:, :6].add(spectral))
        return parts, ld, rows, force

    return kick


def residual_kick(position, momentum, force, origin, duration):
    """A translation in the nine active momenta with the Gaussian part removed."""
    return momentum.at[:, :FIXED].add(
        duration * (force[:, :FIXED] + position[:, :FIXED] - origin[:, :FIXED])
    )


def symmetric(origin, evaluate):
    """One kick, exact reference rotation, one kick. Reuse the starting force."""

    def orbit(initial, dt, steps, root, *context):
        if steps != 1 or initial.position.shape != origin.shape or origin.shape[1] <= FIXED:
            raise ValueError("Require a single rotation and a separate foreground update")
        q = initial.position
        p = residual_kick(q, initial.momentum, initial.logdensity_grad, origin, dt * 0.5)
        y, p = rotate_core(q, p, origin, dt)
        parts, ld, rows, g, c = evaluate(y, root, *context)
        v = residual_kick(y, p, g, origin, dt * 0.5)
        state = IntegratorState(y, v, parts.sum(-1) + ld, g)
        record = dict(position=y, force=g, parts=parts, ld=ld, trial=rows, c=c)
        return state, jax.tree.map(lambda a: a[None], record)

    return orbit


def refreshed(after, kick, template):
    """On a conditional move recompute the score on the retained physical sky."""

    def apply(current, cache, endpoint, accepted, root, diagnostic, *, columns=None):
        new, extra = after(current, cache, endpoint, accepted, root, diagnostic, columns=columns)
        key, z, lp, force, parts, c, index = new

        def recompute():
            checked, _, _, update = kick(z, root, c, template)
            good = jnp.all(jnp.abs(checked - parts) < 1.0e-8, axis=1)
            g = jnp.where(extra["fg_accept"][:, None], update, force)
            return g, good

        g, ok = jax.lax.cond(diagnostic, lambda: (force, jnp.ones_like(accepted)), recompute)
        code = extra["fg_check"] | ((~ok).astype(jnp.int32) << 6)
        extra.update(fg_force=g, fg_valid=code == 0, fg_check=code)
        return (key, z, lp, g, parts, c, index), extra

    return apply
