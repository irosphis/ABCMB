"""Reuse four-source factors in a full ABCMB Kvaerno5 step and its forward sensitivities."""

from typing import NamedTuple

import diffrax
import equinox as eqx
import jax
import jax.numpy as jnp

from .feedback import apply, assemble, elimination, layout, reduce_columns


class StageFactors(NamedTuple):
    sweeps: tuple
    inverse_diagonal: jax.Array
    frozen: jax.Array
    response: jax.Array
    channels: jax.Array


def factor(a, scale, indices):
    """Store the tridiagonal reduction and W (I - V W)^-1 once per node."""
    src, dest = indices
    lower, diag, upper = -scale*a.lower, 1.-scale*a.diagonal, -scale*a.upper
    sweeps, diagonal = elimination(lower, diag, upper)
    inverse = 1./diagonal
    response = scale*a.response
    frozen = scale*a.frozen
    response = response.at[dest].add(frozen @ response[src])
    w = inverse[:, None] * reduce_columns(sweeps, response)
    small = jnp.eye(4, dtype=w.dtype) - a.channels @ w
    return StageFactors(sweeps, inverse, frozen, w @ jnp.linalg.inv(small), a.channels)


def substitute(f, rhs, indices):
    src, dest = indices
    rhs = rhs.at[dest].add(f.frozen @ rhs[src])
    z = f.inverse_diagonal[:, None] * reduce_columns(f.sweeps, rhs)
    return z + f.response @ (f.channels @ z)


def step(pe, t0, t1, y, args, conv_weight=100.):
    """Evaluate an isolated step, including an implicit JVP of the physical equation."""
    tab = diffrax.Kvaerno5.tableau
    dt = t1 - t0
    scale = dt * tab.a_diagonal[1]
    k, bg, params, switch = args
    indices = layout(pe)
    times = t0 + dt*jnp.asarray(tab.c)

    def node(t):
        return factor(assemble(pe, t, k, switch, bg, params), scale, indices)

    # No derivatives through the linear solver. custom_linear_solve
    # differentiates the equation at the computed stage root.
    factors = jax.tree.map(jax.lax.stop_gradient, jax.vmap(node)(times[:5]))
    physical = eqx.filter_jit(pe.get_derivatives)
    slopes = [physical(t0, y, args)]
    conv = 0.

    def implicit(t, base, data):
        def matrix(x):
            return x - scale*physical(t, x, args)

        def solve(matvec, rhs):
            def apply(b):
                return substitute(data, b[:, None], indices)[:, 0]
            u = apply(rhs)
            # Use the original, unsplit RHS for the physical residual.
            correction = apply(matvec(u) - rhs)
            return u - correction, correction

        return jax.lax.custom_linear_solve(matrix, physical(t, base, args), solve, has_aux=True)

    for i, row in enumerate(tab.a_lower):
        base = y + dt*sum(w*f for w, f in zip(row, slopes, strict=True))
        data = jax.tree.map(lambda a: a[min(i, 4)], factors)
        slope, correction = implicit(times[i], base, data)
        slopes.append(slope)
        conv += jax.lax.stop_gradient(jnp.abs(scale*correction))

    estimate = jnp.abs(dt*sum(w*f for w, f in zip(tab.b_error, slopes, strict=True)))
    return base + scale*slopes[-1], estimate + conv_weight*conv, dt*jnp.stack(slopes)


@eqx.filter_custom_jvp
def _roots(field, times, dt, y, args, slopes, factors, *, indices):
    """Supply the batched derivative of the seven physical stage equations."""
    return slopes


@_roots.def_jvp
def _root_tangents(primals, tangents, *, indices):
    # Evaluate all source terms in one physical call as in ABCMB's
    # _implicit_slopes_jvp. Never differentiate the probe or factors.
    _, _, _, _, _, slopes, factors = primals
    tab = diffrax.Kvaerno5.tableau
    gamma = tab.a_diagonal[1]
    increments = [jnp.zeros_like(slopes[0])]
    for i, row in enumerate(tab.a_lower):
        lower = sum(w*f for w, f in zip(row, slopes[:i+1], strict=True))
        increments.append(lower + gamma*slopes[i+1])
    delta = jnp.stack(increments)

    def sources(field, ts, h, initial, args):
        return jax.vmap(field, in_axes=(0, 0, None))(ts, initial + h*delta, args)

    _, rhs = eqx.filter_jvp(sources, primals[:5], tangents[:5])
    if rhs is None:
        return slopes, tuple(jnp.zeros_like(f) for f in slopes)
    directions = [rhs[0]]
    for i, row in enumerate(tab.a_lower):
        shift = sum(w*f for w, f in zip(row, directions, strict=True)) / gamma
        data = jax.tree.map(lambda x: x[min(i, 4)], factors)
        target = rhs[i+1] + shift
        directions.append(substitute(data, target[:, None], indices)[:, 0] - shift)
    return slopes, tuple(directions)


def grouped_step(pe, t0, t1, y, args, conv_weight=100.):
    """Batch physical derivative sources and reuse the assembled linear operators."""
    tab = diffrax.Kvaerno5.tableau
    dt = t1 - t0
    ts = jnp.concatenate((jnp.atleast_1d(t0), t0 + dt*jnp.asarray(tab.c)))
    inputs = eqx.filter_jit(pe.get_derivatives), ts, dt, y, args
    physical, times, h, initial, values = jax.tree.map(
        lambda x: jax.lax.stop_gradient(x) if eqx.is_inexact_array(x) else x, inputs)
    k, bg, params, switch = values
    indices = layout(pe)
    scale = tab.a_diagonal[1] * h

    def node(t):
        operator = assemble(pe, t, k, switch, bg, params)
        return operator, factor(operator, scale, indices)

    nodes = jax.vmap(node)(times[1:6])
    slopes = [physical(times[0], initial, values)]
    conv = 0.
    for i, row in enumerate(tab.a_lower):
        base = initial + h*sum(w*f for w, f in zip(row, slopes, strict=True))
        op, data = jax.tree.map(lambda x: x[min(i, 4)], nodes)
        rhs = apply(op, base[:, None], indices)
        slope = substitute(data, rhs, indices)[:, 0]
        residual = slope - physical(times[i+1], base + scale*slope, values)
        correction = substitute(data, residual[:, None], indices)[:, 0]
        slopes.append(slope - correction)
        conv += jnp.abs(scale*correction)
    slopes = _roots(*inputs, tuple(slopes), nodes[1], indices=indices)
    estimate = jnp.abs(dt*sum(w*f for w, f in zip(tab.b_error, slopes, strict=True)))
    final = y + dt*sum(w*f for w, f in zip(tab.a_lower[-1], slopes[:-1], strict=True))
    return final + dt*tab.a_diagonal[1]*slopes[-1], estimate + conv_weight*conv, dt*jnp.stack(slopes)
