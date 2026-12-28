"""The frozen slopes can carry nonzero incoming right-hand sides."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from research.planck.hmc.operator.active import reduced_solve


@pytest.mark.parametrize("size", [7, 34, 85, 100])
def test_active_implicit_rows_and_jvp(size):
    rng = np.random.default_rng(size)
    active = np.sort(rng.choice(103, size=size, replace=False))
    rows = jnp.asarray(rng.normal(scale=0.01, size=(2, size, 103)))
    rhs = jnp.asarray(rng.normal(size=(2, 103, 4)))
    tangent = jnp.asarray(rng.normal(scale=0.01, size=rows.shape))

    def solve(a, b, reduced):
        matrix = jnp.broadcast_to(jnp.eye(103), (2, 103, 103)).at[:, active].add(a)
        if reduced:
            return reduced_solve(matrix, b, active)
        return jnp.linalg.solve(matrix, b)

    def compare(short):
        return jax.jvp(lambda x, y: solve(x, y, short), (rows, rhs), (tangent, -rhs))

    for actual, full in zip(compare(True), compare(False)):
        np.testing.assert_allclose(actual, full, rtol=2.e-12, atol=2.e-12)


def test_construct_small_system_from_the_physical_field():
    from research.planck.hmc.operator.active import solve_from_rhs

    rng = np.random.default_rng(721)
    active = np.asarray([0, 1, 2, 3, 100, 101, 102])
    rows = jnp.asarray(rng.normal(size=(7, 103)))
    vector = jnp.asarray(rng.normal(size=103))
    direction = jnp.asarray(rng.normal(size=(7, 103)))

    def evaluate(a, b, scale):
        field_matrix = jnp.zeros((103, 103)).at[active].set(a)
        exact = jnp.linalg.solve(jnp.eye(103) - scale * field_matrix, b)
        small = solve_from_rhs(lambda x: field_matrix @ x, scale, b, active)
        return exact, small

    for exact, small in jax.jvp(evaluate, (rows, vector, 0.02), (direction, -vector, 0.07)):
        np.testing.assert_allclose(small, exact, rtol=2.e-12, atol=2.e-12)


def test_complete_active_step_retains_dense_slopes_and_frozen_values():
    import diffrax
    from research.planck.hmc.operator.late_step import reduced_step

    rng = np.random.default_rng(27)
    active = np.asarray([0, 2, 3, 9, 11, 14, 16])
    base = jnp.zeros((18, 18)).at[active].set(rng.normal(size=(len(active), 18)))
    y = jnp.asarray(rng.normal(size=18))
    tab = diffrax.Kvaerno5.tableau

    def evaluate(p):
        t0, dt = 0.031, 0.075
        def matrix(t):
            return base * jnp.exp(p * t)

        out, _, slopes = reduced_step(lambda t, x: matrix(t) @ x, t0, t0 + dt, y, active)
        f = [matrix(t0) @ y]
        for c, coeff in zip(tab.c, tab.a_lower, strict=True):
            a = matrix(t0 + dt * c)
            part = y + dt * sum(w * v for w, v in zip(coeff, f, strict=True))
            f.append(jnp.linalg.solve(jnp.eye(len(y)) - tab.a_diagonal[1] * dt * a, a @ part))
        return out, slopes, part + tab.a_diagonal[1] * dt * f[-1], dt * jnp.stack(f)

    for out, slopes, ref, stages in jax.jvp(evaluate, (0.6,), (1.,)):
        np.testing.assert_allclose(out, ref, rtol=1e-12, atol=1e-13)
        np.testing.assert_allclose(slopes, stages, rtol=1e-12, atol=1e-13)
