"""First-order stage sensitivities, including dense output and moving time nodes."""

import sys
from pathlib import Path

import diffrax
import jax
import jax.numpy as jnp
import numpy as np
import pytest

sys.path.append(str(Path(__file__).resolve().parents[1]))
from abcmb.main import Model
from abcmb.utils.fixediter_kvaerno5 import (
    FixedIterKvaerno5,
    banded_apply,
    banded_factor,
    coloring,
    cyclic_inverse,
    hierarchy_apply,
    hierarchy_dropped,
    hierarchy_factor,
)


TAILS = ((2, 5), (7, 11))
N = 12
TABLE = diffrax.Kvaerno5.tableau
RNG = np.random.default_rng(781)
COUPLING = jnp.asarray(
    RNG.normal(size=(N, N)) * ~hierarchy_dropped(N, TAILS) * coloring(N, TAILS)[1]
)
POINT = jnp.array([0.1, 0.015, 0.7, 0.23, 1.2])


def operator(t, p):
    rates = -jnp.geomspace(1.0, 2000.0, N) * (1 + 0.02 * jnp.sin(t * p[0]))
    return jnp.diag(rates) + (0.3 * t + p[1]) * COUPLING


def rhs(t, y, params):
    return operator(t, params) @ y


def unpack(x):
    start, h, amp = x[:3]
    initial = amp * jnp.linspace(0.1, 1.0, N)
    return start, h, initial, x[3:]


def dense(x):
    start, h, initial, params = unpack(x)
    f = [rhs(start, initial, params)]
    for i, row in enumerate(TABLE.a_lower, start=1):
        A = operator(start + h * TABLE.c[i - 1], params)
        y = initial + h * sum(a * value for a, value in zip(row, f))
        f.append(jnp.linalg.solve(jnp.eye(N) - h * TABLE.a_diagonal[i] * A, A @ y))
    final = y + h * TABLE.a_diagonal[-1] * f[-1]
    return jnp.vstack((final, h * jnp.stack(f)))


def advance(x, implicit, rolled=True, precision="fp64"):
    start, h, initial, params = unpack(x)
    solver = FixedIterKvaerno5(
        structure=(), schur_tails=TAILS, implicit_jvp=implicit, roll_chord=rolled,
        linear_precision=precision,
    )
    term = diffrax.ODETerm(rhs)
    st = solver.init(term, start, start + h, initial, params)
    y, _, info, _, _ = solver.step(term, start, start + h, initial, params, st, False)
    return jnp.vstack((y, info["k"]))


@pytest.mark.parametrize(
    "mode, rolled", [(True, False), (True, True), ("packed", False), ("banded", True),
                     ("joint", False), ("cyclic", False), ("shared", False), ("colored", False)]
)
def test_implicit_tangents_all_inputs(mode, rolled):
    def paired(x):
        def run(fn):
            return fn(x), jax.jacfwd(fn)(x)

        return run(lambda v: advance(v, mode, rolled)), advance(x, False, rolled), run(dense)

    points = jnp.stack((POINT, POINT * 1.04))
    (y, dy), plain, (expected, expected_dy) = jax.jit(jax.vmap(paired))(points)
    np.testing.assert_allclose(y, plain, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(y, expected, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(dy, expected_dy, rtol=3e-10, atol=2e-10)


def test_parameter_differences():
    direction = jnp.array([0.8, 0.001, 0.02, -0.1, 0.5])
    h = 1e-5
    solve = jax.jit(lambda p: advance(p, True))
    _, tangent = jax.jvp(solve, (POINT,), (direction,))
    difference = (solve(POINT + h * direction) - solve(POINT - h * direction)) / (2 * h)
    np.testing.assert_allclose(tangent, difference, rtol=5e-6, atol=2e-9)


def test_implicit_requires_supported_structure():
    with pytest.raises(ValueError, match="Expected implicit_jvp"):
        Model(implicit_jvp="unsupported", hierarchy_schur=True)
    with pytest.raises(ValueError, match="requires hierarchy_schur"):
        Model(implicit_jvp=True)
    with pytest.raises(ValueError, match="requires the full Jacobian"):
        Model(implicit_jvp=True, hierarchy_schur=True, stage_mode="matrix")


def test_unused_parameter():
    solver = FixedIterKvaerno5(structure=(), schur_tails=TAILS, implicit_jvp=True)
    term = diffrax.ODETerm(lambda t, y, unused: -y)
    y0 = jnp.arange(N, dtype=float)

    def solve(p):
        st = solver.init(term, 0.0, 0.02, y0, p)
        return solver.step(term, 0.0, 0.02, y0, p, st, False)[0]

    _, tangent = jax.jvp(solve, (2.0,), (1.0,))
    np.testing.assert_array_equal(tangent, jnp.zeros_like(y0))


@pytest.mark.parametrize("packed", [False, True])
def test_grouped_schur_batched_directions(packed):
    tails = ((7, 17), (20, 28), (31, 46), (49, 64), (67, 82), (85, 100))
    n = 103
    mask = ~hierarchy_dropped(n, tails) & coloring(n, tails)[1]
    rng = np.random.default_rng(52)
    A = jnp.asarray(rng.normal(size=(3, n, n)) * mask)
    rhs = jnp.asarray(rng.normal(size=(3, 4, n)))
    scale = 0.02

    def solve(a, r):
        fac = banded_factor(lambda x: a @ x, jnp.zeros(n), scale, tails, packed)
        apply = hierarchy_apply if packed else banded_apply
        return jax.vmap(lambda b: apply(fac, b, tails))(r)

    got = jax.jit(jax.vmap(solve))(A, rhs)
    want = np.linalg.solve(np.eye(n) - scale * np.array(A), np.array(rhs).transpose(0, 2, 1))
    np.testing.assert_allclose(got, want.transpose(0, 2, 1), atol=2e-12, rtol=1e-11)


@pytest.mark.parametrize("mode", ["packed", "colored"])
def test_grouping_rejects_nonlocal_tail_entry(mode):
    solver = FixedIterKvaerno5(structure=(), schur_tails=TAILS, implicit_jvp=mode)
    A = -jnp.eye(N).at[2, 4].set(0.2)
    term = diffrax.ODETerm(lambda t, y, args: A @ y)
    y = jnp.ones(N)
    init = solver.init(term, 0.0, 0.01, y, None)
    result = solver.step(term, 0.0, 0.01, y, None, init, False)
    assert result[3] > 1e-10


@pytest.mark.parametrize("mode", [False, True, "packed", "banded"])
def test_benchmark_passes_requested_mode(mode, monkeypatch):
    # Keep the CLI-facing helper from collapsing the two grouped choices to True.
    pytest.importorskip("blackjax")
    pytest.importorskip("clipy")
    planck = Path(__file__).resolve().parents[1] / "research" / "planck"
    monkeypatch.syspath_prepend(str(planck))
    monkeypatch.syspath_prepend(str(planck / "hmc"))
    import boltzmann

    class Requested(Exception):
        pass

    def check(**options):
        got = options.get("implicit_jvp", False)
        assert got == mode and type(got) is type(mode)
        raise Requested

    monkeypatch.setattr(boltzmann, "Model", check)
    with pytest.raises(Requested):
        boltzmann.prepare(None, implicit_jvp=mode)


@pytest.mark.parametrize("size", [1, 3, 8, 10, 15, 17])
def test_cyclic_tail_inverse(size):
    rng = np.random.default_rng(800 + size)
    matrices = []
    for scale in [0., 1.e-5, 1., 300.]:
        edge = rng.uniform(0.1, 1, size - 1) * scale
        matrices.append(np.diag(1. + rng.random(size)) + np.diag(edge, 1) - np.diag(edge, -1))
    a = np.stack(matrices)
    actual = np.asarray(jax.jit(cyclic_inverse)(jnp.asarray(a)))
    np.testing.assert_allclose(actual, np.linalg.inv(a), atol=1e-11, rtol=1e-10)
    np.testing.assert_allclose(a @ actual, np.broadcast_to(np.eye(size), a.shape), atol=1e-10)


def test_cyclic_invalid_pivot():
    with pytest.raises(Exception, match="Invalid cyclic reduction pivot"):
        jax.block_until_ready(cyclic_inverse(jnp.zeros((2, 3, 3))))


@pytest.mark.parametrize("precision", ["mixed", "fp32"])
def test_linear_precision(precision):
    core_type = jnp.float64 if precision == "mixed" else jnp.float32
    M = jnp.eye(N) - 0.005 * operator(POINT[0], POINT[3:])
    top, inverse, coupling = hierarchy_factor(M, TAILS, cyclic=True, precision=precision)
    assert top.dtype == core_type and inverse.dtype == coupling.dtype == jnp.float32

    # A nonautonomous stiff problem with derivatives in the initial state,
    # start time, step length and two physical parameters.
    step = lambda p: advance(p, "cyclic", precision=precision)
    x, dx = jax.jit(lambda p: (step(p), jax.jacfwd(step)(p)))(POINT)
    assert x.dtype == dx.dtype == jnp.float64
    np.testing.assert_allclose(x, dense(POINT), rtol=1e-9, atol=1e-10)
    ref = jax.jacfwd(dense)(POINT)
    assert np.linalg.norm(dx - ref) / np.linalg.norm(ref) < 2e-6
