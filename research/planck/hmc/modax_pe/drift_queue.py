"""Interleave independent chain groups across consecutive BlackJAX Verlet drifts.

Only known positions are sent to the CPU. The first group of the next drift
has already completed its current kick when the last group is scheduled.
Each trajectory drains the queue before the foreground and Metropolis steps.
"""

import jax
import jax.numpy as jnp
from blackjax.mcmc import integrators

from score import make_force, pullback


def trajectory(host, spectra, decode, shift, score, *, lowe, width):
    """Queue one exact thermal history while the prior group evolves on device."""
    if shift.ndim != 2 or shift.shape[1] < 6 or width < 1 or len(shift) % width:
        raise ValueError("Require a complete coordinate shift for each chain")
    n = len(shift)
    groups = n // width
    if groups < 2:
        raise ValueError("Cross-drift overlap requires independent groups")
    offsets = shift.reshape(groups, width, -1)
    left, drift, right = integrators.velocity_verlet_coefficients
    kick = integrators.euclidean_momentum_update_fn(lambda p: 0.5 * jnp.sum(p * p))
    proposal = make_force(score, lowe)

    def run(start, dt, steps, root, geometry, initial_columns):
        if steps < 2 or start.position.shape != shift.shape:
            raise ValueError("Require at least two drifts and the original chain order")
        if initial_columns.ndim != 4 or initial_columns.shape[:2] != (6, n):
            raise ValueError("Keep one set of six physical columns per chain")
        count = steps * groups
        columns = initial_columns.reshape(6, groups, width, *initial_columns.shape[2:])
        states = jax.tree.map(lambda a: a.reshape(groups, width, *a.shape[1:]), start)

        def physical(q, index):
            return decode(q @ root.T + offsets[index])[:2]

        def prepare(batch, index):
            current = jax.tree.map(lambda a: a[index], batch)
            p, v, _ = kick(current.momentum, current.logdensity_grad, dt, left)
            q = current.position + dt * drift * v
            rows, ld = physical(q, index)
            return q, p, rows, ld

        def advance(carry, i):
            batch, saved, ready, receipt = carry
            index = i % groups
            q, p, rows, ld = ready
            # At a wrap, group zero has already completed the previous drift.
            # The final placeholder never reaches the background producer.
            following = prepare(batch, jnp.minimum(i + 1, count - 1) % groups)
            buffers = host(
                rows[:, :6],
                following[2][:, :6],
                i + 1 < count,
                receipt,
                first=index == 0,
            )
            c, jac = spectra(buffers, geometry)
            if jac.shape != (6, *c.shape) or len(c) != width:
                raise ValueError("Every group needs its own fresh spectrum and derivatives")
            parts, gx, gc = proposal(rows, c)
            # Differentiate only the inexpensive coordinate map here. The CPU
            # request, the sky, and all likelihood terms use the same saved rows.
            _, backward = jax.vjp(lambda x: physical(x, index), q)
            (force,) = backward((pullback(gx, gc, jac), jnp.ones_like(ld)))
            p, _, _ = kick(p, force, dt, right, is_last_call=True)
            result = integrators.IntegratorState(q, p, parts.sum(-1) + ld, force)
            batch = jax.tree.map(lambda a, x: a.at[index].set(x), batch, result)
            saved = saved.at[:, index].set(jac)
            record = dict(position=q, force=force, parts=parts, ld=ld, trial=rows, c=c)
            return (batch, saved, following, c[0, 0, 2].astype(q.dtype)), record

        init = states, columns, prepare(states, 0), jnp.zeros((), shift.dtype)
        (end, last, _, _), traces = jax.lax.scan(advance, init, jnp.arange(count))
        end = jax.tree.map(lambda a: a.reshape(n, *a.shape[2:]), end)
        history = jax.tree.map(lambda a: a.reshape(steps, n, *a.shape[2:]), traces)
        return end, history, last.reshape(initial_columns.shape)

    return run
