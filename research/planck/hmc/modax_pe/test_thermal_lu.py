"""FP64 chord solve contracts on the scalar and coupled chemistry systems."""

import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import pytest

from .thermal_lu import LocalChemistry, ThermalLU, factors


def solve(a, b):
    return lx.linear_solve(lx.MatrixLinearOperator(a), b, solver=ThermalLU()).value


@pytest.mark.parametrize(
    "a",
    (
        [[-0.75]],
        [[0.0, 2.0], [1.5, -0.2]],
        [[1.0, 3.0], [-1.0, 0.0]],
        [[-2e-12, 0.1], [-9.1, 1.2e4]],
        [[0.5, -1.2e-4], [0.0, 15.2]],
    ),
)
def test_pivoted_chord_and_derivatives(a):
    with jax.enable_x64():
        a = jnp.asarray(a)
        b = jnp.array([0.81, -0.3])[: len(a)]
        da = (jnp.arange(a.size).reshape(a.shape) - 1.1) / 30.0
        db = b**2
        solution, tangent = jax.jit(lambda a, b, da, db: jax.jvp(solve, (a, b), (da, db)))(
            a, b, da, db
        )
        x = np.linalg.solve(a, b)
        dot = np.linalg.solve(a, db - da @ x)
        np.testing.assert_allclose(solution, x, rtol=3e-13, atol=1e-14)
        np.testing.assert_allclose(tangent, dot, rtol=3e-13, atol=1e-14)
        at, bt = jax.jit(jax.grad(lambda a, b: jnp.vdot(solve(a, b), db), (0, 1)))(a, b)
        adjoint = np.linalg.solve(a.T, db)
        np.testing.assert_allclose(bt, adjoint, rtol=3e-13, atol=1e-14)
        np.testing.assert_allclose(at, -np.outer(adjoint, x), rtol=3e-13, atol=1e-14)


def test_batch_has_independent_pivots_and_singular_status():
    with jax.enable_x64():
        matrices = jnp.array(
            [[[1.0, 2.0], [0.1, 3.0]], [[0.0, 2.0], [1.0, 3.0]], [[2.0, 1.0], [4.0, 2.0]]]
        )
        b = jnp.array([0.6, 0.1])

        def one(a):
            r = lx.linear_solve(lx.MatrixLinearOperator(a), b, solver=ThermalLU(), throw=False)
            return r.value, r.result == lx.RESULTS.successful

        values, good = jax.jit(jax.vmap(one))(matrices)
        np.testing.assert_array_equal(good, [True, True, False])
        for a, x in zip(matrices[:2], values[:2], strict=True):
            np.testing.assert_allclose(a @ x, b, atol=1e-14)


def test_scalar_state_and_guards():
    with jax.enable_x64():
        solver = ThermalLU()
        x, status, _ = solver.compute(factors(jnp.array([[2.0]])), jnp.array(3.0), {})
        assert x.shape == () and float(x) == 1.5 and status == lx.RESULTS.successful
        for matrix in (jnp.eye(3), jnp.eye(2, dtype=jnp.float32), jnp.ones((1, 2))):
            with pytest.raises(ValueError, match="FP64"):
                factors(matrix)
        with pytest.raises(TypeError, match="atomic rate"):
            LocalChemistry(object())
