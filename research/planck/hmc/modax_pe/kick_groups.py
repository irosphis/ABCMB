"""Overlap CPU and GPU work across successive physical kicks of independent chains."""

import jax
import jax.numpy as jnp
from blackjax.mcmc.integrators import IntegratorState
from score import make_force, pullback

from .split_hmc import physical_pullback, rotate


def interleave(center, shift, groups, decode, joint, value, score, *, lowe=None, adjoint=False):
    """Step one group at a time, filling the host queue once per orbit.

    The queue holds a private copy of six physical coordinates. Carrying
    the decoded inputs avoids reconstructing them under a different XLA
    fusion when a previously enqueued group reaches the front.
    """
    if groups < 2 or center.shape != shift.shape or len(shift) % (2 * groups):
        raise ValueError("Need at least two equal independent groups of complete pairs")
    rows = len(shift) // groups
    shape = (groups, rows, shift.shape[1])
    origins, offsets = center.reshape(shape), shift.reshape(shape)
    proposal = make_force(score, lowe)

    def orbit(initial, dt, steps, root, force_inputs, target_inputs):
        if initial.position.shape != shift.shape or steps < 1:
            raise ValueError("Invalid grouped orbit")
        first_value = groups * steps
        count = first_value + groups
        half = 0.5 * dt
        z, p = rotate(initial.position, initial.momentum, center, half)
        x = decode(z @ root.T + shift)[0]
        carry = (z.reshape(shape), p.reshape(shape), x.reshape(shape), jnp.zeros((), z.dtype))

        def advance(state, index):
            q, v, physical, receipt = state
            i = index % groups
            u, w, trial = q[i], v[i], physical[i]
            origin, offset = origins[i], offsets[i]
            at_end = index >= first_value
            following = physical[(i + 1) % groups, :, :6]
            # When the last group is being evaluated, group zero has
            # already finished this kick and holds its actual next input.
            queue = (following, index + 1 < count, receipt, index + 1 == first_value, i == 0)

            def kick():
                if adjoint:
                    return joint(trial, force_inputs, contract=True, queue=queue)
                c, jac = joint(trial[:, :6], force_inputs, queue=queue)
                parts, gx, gc = proposal(trial, c)
                return c, parts, pullback(gx, gc, jac)

            def endpoint():
                c = value(trial[:, :6], target_inputs, queue=queue)
                return c, score(trial, c), jnp.zeros_like(trial)

            c, parts, gradient = jax.lax.cond(at_end, endpoint, kick)
            _, ld, backward = physical_pullback(u, root, lambda a: decode(a + offset))
            g = jnp.where(at_end, jnp.zeros_like(u), backward(gradient))
            record = {"position": u, "force": g, "parts": parts, "ld": ld, "trial": trial, "c": c}

            # Keep the two original half rotations around each kick.
            # The final rotation stops at the physical MH endpoint.
            moved = rotate(u, w + dt * (g + (u - origin)), origin, half)
            further = rotate(*moved, origin, half)
            again = index + groups < first_value
            nq, nv = jax.tree.map(lambda a, b: jnp.where(again, a, b), further, moved)
            nq, nv = jnp.where(at_end, u, nq), jnp.where(at_end, w, nv)
            nx = decode(nq @ root.T + offset)[0]
            return (
                q.at[i].set(nq),
                v.at[i].set(nv),
                physical.at[i].set(nx),
                c[0, 0, 2].astype(z.dtype),
            ), record

        (_, momentum, _, _), path = jax.lax.scan(advance, carry, jnp.arange(count))
        trace = jax.tree.map(lambda t: t.reshape(steps + 1, len(shift), *t.shape[2:]), path)
        last = jax.tree.map(lambda t: t[-1], trace)
        state = IntegratorState(
            last["position"],
            momentum.reshape(shift.shape),
            last["parts"].sum(-1) + last["ld"],
            last["force"],
        )
        return state, trace

    return orbit
