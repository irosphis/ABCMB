"""Full Kvaerno5 step specialized to a uniform, linear active row set."""

import diffrax
import jax
import jax.numpy as jnp


def reduced_step(field, t0, t1, y0, active, conv_weight=100.):
    """Return the step, controller error and dense interpolation slopes.

    The caller must ensure that all stages use the same active rows.
    The field is linear in the original 103-component state. Frozen
    values enter through the full intercept at y0 for every stage.
    """
    tab = diffrax.Kvaerno5.tableau
    h = t1 - t0
    gh = tab.a_diagonal[1] * h
    size = len(active)
    eye = jnp.eye(size, dtype=y0.dtype)
    basis = jnp.zeros((size, y0.size), dtype=y0.dtype).at[:, active].set(eye)
    states = jnp.concatenate((basis, y0[None]))
    nodes = t0 + h * jnp.asarray(tab.c[:5])

    def sample(t):
        output = jax.vmap(field, in_axes=(None, 0))(t, states)[:, active]
        return output[:-1].T, output[-1]

    matrices, intercepts = jax.vmap(sample)(nodes)
    inverses = jnp.linalg.inv(eye - gh * matrices)
    slopes = [field(t0, y0)[active]]
    conv = 0.
    for i, row in enumerate(tab.a_lower):
        idx = min(i, 4)
        a, inverse, base = matrices[idx], inverses[idx], intercepts[idx]
        increment = h * sum(c * f for c, f in zip(row, slopes, strict=True))
        slope = inverse @ (base + a @ increment)
        correction = inverse @ (slope - (base + a @ (increment + gh * slope)))
        slopes.append(slope - correction)
        conv = conv + jnp.abs(gh * correction)

    delta = increment + gh * slopes[-1]
    estimate = jnp.abs(h * sum(c * f for c, f in zip(tab.b_error, slopes, strict=True)))
    y1 = y0.at[active].add(delta)
    error = jnp.zeros_like(y0).at[active].set(estimate + conv_weight * conv)
    stages = jnp.zeros((len(slopes), y0.size), dtype=y0.dtype).at[:, active].set(h * jnp.stack(slopes))
    return y1, error, stages
