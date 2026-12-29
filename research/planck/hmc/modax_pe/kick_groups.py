"""Overlap CPU and GPU work across successive physical kicks of independent chains."""

import jax
import jax.numpy as jnp
from blackjax.mcmc.integrators import IntegratorState
from foreground import FIXED
from score import make_force, pullback

from .split_hmc import physical_pullback, probe, rotate


def rotate_core(z, p, center, angle):
    """Leave the whitened foreground residuals and their momenta exactly unchanged."""
    q, v = rotate(z[..., :FIXED], p[..., :FIXED], center[..., :FIXED], angle)
    return (
        jnp.concatenate((q, z[..., FIXED:]), axis=-1),
        jnp.concatenate((v, p[..., FIXED:]), axis=-1),
    )


def gaussian_prefix(score, z, center):
    """Use the analytic Gaussian score on the first three whitened coordinates."""
    return jnp.concatenate((center[:, :3] - z[:, :3], score[:, 3:]), axis=-1)


def interleave(
    center,
    shift,
    groups,
    decode,
    joint,
    value,
    score,
    *,
    lowe=None,
    adjoint=False,
    join_values=False,
    grid_kicks=False,
    inner_steps=1,
    separate_foreground=False,
    tau_kick=False,
):
    """Step one group at a time, filling the host queue once per orbit.

    The queue holds a private copy of six physical coordinates. Carrying
    the decoded inputs avoids reconstructing them under a different XLA
    fusion when a previously enqueued group reaches the front.
    """
    if groups < 2 or center.shape != shift.shape or len(shift) % (2 * groups):
        raise ValueError("Need at least two equal independent groups of complete pairs")
    if join_values and (groups < 4 or groups % 2):
        raise ValueError("Need at least four equal groups to overlap a double-width endpoint")
    if inner_steps < 1 or (inner_steps > 1 and (not join_values or adjoint)):
        raise ValueError("Inner steps require joined endpoints and explicit physical columns")
    if separate_foreground and (inner_steps != 1 or shift.shape[1] <= FIXED):
        raise ValueError("Separate foreground refresh needs one kick and a foreground block")
    if tau_kick and not (separate_foreground and adjoint and join_values):
        raise ValueError("The tau kick needs joined endpoints and a nine-coordinate local force")
    flow = rotate_core if separate_foreground else rotate
    if inner_steps > 1:
        from .timescale import half_angles, inner_orbit, regroup
    rows = len(shift) // groups
    shape = (groups, rows, shift.shape[1])
    origins, offsets = center.reshape(shape), shift.reshape(shape)
    proposal = make_force(score, lowe)

    def orbit(initial, dt, steps, root, force_inputs, target_inputs):
        if initial.position.shape != shift.shape or steps < 1:
            raise ValueError("Invalid grouped orbit")
        first_value = groups * steps
        count = first_value if join_values else first_value + groups
        half = 0.5 * dt if inner_steps == 1 else half_angles(dt, inner_steps, shift.shape[-1])
        z, p = flow(initial.position, initial.momentum, center, half)
        first_probe = probe(z) if grid_kicks else z
        x = decode(first_probe @ root.T + shift)[0]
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
            crossing = index + 1 == first_value
            if join_values:
                # The first two groups have already reached their MH
                # positions when the final force callback requests them.
                first = physical[:2, :, :6].reshape(2 * rows, 6)
                queue = (following, True, receipt, crossing, i == 0, first)
            else:
                queue = (following, index + 1 < count, receipt, crossing, i == 0)

            def kick():
                if adjoint:
                    return joint(trial, force_inputs, contract=True, queue=queue)
                c, jac = joint(trial[:, :6], force_inputs, queue=queue)
                parts, gx, gc = proposal(trial, c)
                return c, parts, pullback(gx, gc, jac)

            def endpoint():
                c = value(trial[:, :6], target_inputs, queue=queue)
                return c, score(trial, c), jnp.zeros_like(trial)

            if inner_steps > 1:
                c, jac = joint(trial[:, :6], force_inputs, queue=queue)
                pair, record = inner_orbit(
                    u,
                    w,
                    trial,
                    origin,
                    offset,
                    root,
                    dt,
                    inner_steps,
                    c,
                    jac,
                    decode,
                    proposal,
                    grid_kicks=grid_kicks,
                )
                moved = flow(*pair, origin, half)
            else:
                c, parts, gradient = kick() if join_values else jax.lax.cond(at_end, endpoint, kick)
                location = jnp.where(at_end, u, probe(u)) if grid_kicks else u
                _, ld, backward = physical_pullback(location, root, lambda a: decode(a + offset))
                g = jnp.where(at_end, jnp.zeros_like(u), backward(gradient))
                if tau_kick:
                    g = gaussian_prefix(g, u, origin)
                record = {
                    "position": u,
                    "force": g,
                    "parts": parts,
                    "ld": ld,
                    "trial": trial,
                    "c": c,
                }

                # Keep the two original half rotations around each kick.
                # The final rotation stops at the physical MH endpoint.
                # Pull back the full score first. A lower triangular metric
                # couples foreground responses into the nine active forces.
                v_next = w + dt * (g + (u - origin))
                if tau_kick:
                    v_next = jnp.concatenate((w[:, :3], v_next[:, 3:]), axis=-1)
                if separate_foreground:
                    v_next = jnp.concatenate((v_next[:, :FIXED], w[:, FIXED:]), axis=-1)
                moved = flow(u, v_next, origin, half)
            further = flow(*moved, origin, half)
            again = index + groups < first_value
            nq, nv = jax.tree.map(lambda a, b: jnp.where(again, a, b), further, moved)
            nq, nv = jnp.where(at_end, u, nq), jnp.where(at_end, w, nv)
            # Only another interior kick may read the rounded query.
            # Always prefetch endpoint thermodynamics at the unrounded state.
            query = jnp.where(again, probe(nq), nq) if grid_kicks else nq
            nx = decode(query @ root.T + offset)[0]
            return (
                q.at[i].set(nq),
                v.at[i].set(nv),
                physical.at[i].set(nx),
                c[0, 0, 2].astype(z.dtype),
            ), record

        (q, momentum, physical, receipt), path = jax.lax.scan(advance, carry, jnp.arange(count))
        if inner_steps > 1:
            path = jax.tree.map(lambda a: regroup(a, steps, groups, inner_steps), path)
        if join_values:
            # The value-only solve carries no parameter directions. Merge
            # groups only after their last kick, preserving pair ordering.
            size = groups // 2
            joined = (size, 2 * rows, shift.shape[1])
            positions = q.reshape(joined)
            trials = physical.reshape(joined)
            joined_offsets = offsets.reshape(joined)

            def accept(previous, i):
                u, trial = positions[i], trials[i]
                following = trials[(i + 1) % size, :, :6]
                queue = (following, i + 1 < size, previous, False, i == 0)
                c = value(trial[:, :6], target_inputs, queue=queue)
                ld = decode(u @ root.T + joined_offsets[i])[1]
                result = dict(
                    position=u,
                    force=jnp.zeros_like(u),
                    parts=score(trial, c),
                    ld=ld,
                    trial=trial,
                    c=c,
                )
                return c[0, 0, 2].astype(z.dtype), result

            _, end = jax.lax.scan(accept, receipt, jnp.arange(size))

            def append(history, final):
                split = final.reshape(groups, rows, *final.shape[2:])
                return jnp.concatenate((history, split), axis=0)

            path = jax.tree.map(append, path, end)

        trace = jax.tree.map(
            lambda t: t.reshape(steps * inner_steps + 1, len(shift), *t.shape[2:]), path
        )
        last = jax.tree.map(lambda t: t[-1], trace)
        state = IntegratorState(
            last["position"],
            momentum.reshape(shift.shape),
            last["parts"].sum(-1) + last["ld"],
            last["force"],
        )
        return state, trace

    return orbit
