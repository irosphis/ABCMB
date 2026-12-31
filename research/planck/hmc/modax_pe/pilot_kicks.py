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


def fixed_pullback(decode, score, lowe=None, *, center=None):
    """Keep the score, transform, Jacobian and foreground terms position dependent."""
    evaluate = make_force(score, lowe)

    if center is not None:
        center = jnp.asarray(center)
        if center.shape != (6,):
            raise ValueError("Expected a common six-dimensional reference point")

    def kick(z, root, sky, template):
        expected = (6,) if center is None else (7, 6)
        if (
            sky.ndim != 3
            or sky.shape[0] != z.shape[0]
            or template.shape != (*expected, *sky.shape[1:])
        ):
            raise ValueError("Supply a fixed response basis per physical cosmology coordinate")
        rows, ld, backward = physical_pullback(z, root, decode)
        parts, gx, gc = evaluate(rows, sky)
        if center is None:
            spectral = jnp.einsum("dij,bij->bd", template, gc, precision="highest")
        else:
            # First reduce against the actual sky score, then combine the
            # small 7 x 6 array per row. Never form a batch of Jacobians.
            terms = jnp.einsum("adij,bij->bad", template, gc, precision="highest")
            spectral = terms[:, 0] + jnp.einsum(
                "ba,bad->bd", rows[:, :6] - center, terms[:, 1:], precision="highest"
            )
        force = backward(gx.at[:, :6].add(spectral))
        return parts, ld, rows, force

    return kick


def residual_kick(position, momentum, force, origin, duration):
    """A translation in the nine active momenta with the Gaussian part removed."""
    return momentum.at[:, :FIXED].add(
        duration * (force[:, :FIXED] + position[:, :FIXED] - origin[:, :FIXED])
    )


def frame_kick(q, p, g, origin, frame, duration):
    """Translate standard normal momenta in the fitted coordinates."""
    u = (q[:, :FIXED] - origin[:, :FIXED] - frame.center) @ frame.inverse.T
    grad = g[:, :FIXED] @ frame.factor
    return u, p.at[:, :FIXED].add(duration * (grad + u))


def propose(initial, origin, dt, frame=None):
    """First half kick and rotation, before any background is requested."""
    q = initial.position
    if frame is not None:
        u, p = frame_kick(q, initial.momentum, initial.logdensity_grad, origin, frame, dt * 0.5)
        c, s = jnp.cos(dt), jnp.sin(dt)
        v = c * u + s * p[:, :FIXED]
        velocity = c * p[:, :FIXED] - s * u
        # Put the new position back into the original sampler basis.
        y = v @ frame.factor.T + frame.center + origin[:, :FIXED]
        return q.at[:, :FIXED].set(y), p.at[:, :FIXED].set(velocity)
    p = residual_kick(q, initial.momentum, initial.logdensity_grad, origin, dt * 0.5)
    return rotate_core(q, p, origin, dt)


def scored(kick, q, root, projection, template):
    """Keep the optional distance diagnostic outside the score and force."""
    projected = projection if isinstance(projection, tuple) else (projection,)
    return (*kick(q, root, projected[0], template), *projected)


def finish(y, p, origin, dt, output, frame=None):
    """Complete a candidate using its own freshly integrated sky."""
    parts, ld, rows, g, c, *extra = output
    if frame is None:
        v = residual_kick(y, p, g, origin, dt * 0.5)
    else:
        _, v = frame_kick(y, p, g, origin, frame, dt * 0.5)
    state = IntegratorState(y, v, parts.sum(-1) + ld, g)
    record = dict(position=y, force=g, parts=parts, ld=ld, trial=rows, c=c)
    if extra:
        (record["radial_scale"],) = extra
    return state, jax.tree.map(lambda a: a[None], record)


def symmetric(origin, evaluate):
    """One kick, exact reference rotation, one kick. Reuse the starting force."""

    def orbit(initial, dt, steps, root, *context):
        if steps != 1 or initial.position.shape != origin.shape or origin.shape[1] <= FIXED:
            raise ValueError("Require a single rotation and a separate foreground update")
        y, p = propose(initial, origin, dt)
        return finish(y, p, origin, dt, evaluate(y, root, *context))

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
