"""Nested Hamiltonian splitting at a fixed physical cosmology."""

import jax
import jax.numpy as jnp
from score import pullback

from .split_hmc import physical_pullback, probe, rotate


def half_angles(dt, inner_steps, dimension):
    """Slow outer half-step and a fast half-step on the nuisance subspace."""
    if inner_steps < 1 or dimension <= 6:
        raise ValueError("Need cosmology, nuisance coordinates and a positive inner count")
    return jnp.where(jnp.arange(dimension) < 6, 0.5 * dt, 0.5 * dt / inner_steps)


def inner_orbit(
    position,
    momentum,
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
    *,
    grid_kicks,
):
    """Apply all residual kicks between two slow half-rotations.

    The caller has already made the first fast half-rotation. The first
    six rows of root may not mix a nuisance coordinate into cosmology.
    During the remaining fast rotations only the nuisance slice changes.
    Recompute every score, including the calibration response of lowE.
    """
    if jac.shape != (6, *c.shape) or trial.shape != position.shape:
        raise ValueError("Use all six spectral columns and one trial per row")
    delta = dt / inner_steps
    fixed = trial[:, :6]

    def step(state, index):
        z, p = state
        location = probe(z) if grid_kicks else z
        x, ld, backward = physical_pullback(location, root, lambda a: decode(a + offset))
        # A contaminated metric or a future decode with nonlocal parameter
        # dependence must invalidate the trajectory, never use a stale sky.
        # The queue decodes the whole chain batch before the group GEMM.
        # Permit roundoff from the different GEMM sizes and score the exact
        # coordinates used for the physical solve.
        close = jnp.abs(x[:, :6] - fixed) <= 32 * jnp.finfo(x.dtype).eps * (1 + jnp.abs(fixed))
        valid = jnp.all(close, axis=-1) & jnp.all(root[:6, 6:] == 0)
        x = x.at[:, :6].set(fixed)
        parts, gx, gc = proposal(x, c)
        g = backward(pullback(gx, gc, jac))
        g = jnp.where(valid[:, None], g, jnp.nan)
        record = dict(position=z, force=g, parts=parts, ld=ld, trial=x, c=c)
        p = p + delta * (g + (z - origin))

        def advance(pair):
            u, v = pair
            a, b = rotate(u[:, 6:], v[:, 6:], origin[:, 6:], delta)
            return u.at[:, 6:].set(a), v.at[:, 6:].set(b)

        return jax.lax.cond(index + 1 < inner_steps, advance, lambda s: s, (z, p)), record

    return jax.lax.scan(step, (position, momentum), jnp.arange(inner_steps))


def regroup(array, steps, groups, inner_steps):
    """Restore chronological order after a scan over outer steps and groups."""
    if array.shape[:2] != (steps * groups, inner_steps):
        raise ValueError("Unexpected force history shape")
    return (
        array.reshape(steps, groups, *array.shape[1:])
        .swapaxes(1, 2)
        .reshape(steps * inner_steps * groups, *array.shape[2:])
    )
