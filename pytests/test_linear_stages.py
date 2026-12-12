"""Numerical invariants for the opt-in scalar stage operators."""
from pathlib import Path
import sys

import diffrax
import jax
import jax.numpy as jnp
import numpy as np
import pytest

sys.path.append(str(Path(__file__).resolve().parents[1]))
from abcmb.main import Model
from abcmb import species
from abcmb.utils.fixediter_kvaerno5 import (
    FixedIterKvaerno5, coloring, compressed_jacobian,
)


def matrix(t, a):
    return jnp.array([[-a * (1.0 + 3 * t), 4 * t], [t + a, -2.0]])


def reference(t, h, y, a):
    """Independent dense solve at each individual Kvaerno5 node."""
    tab = diffrax.Kvaerno5.tableau
    f = [matrix(t, a) @ y]
    for i, c in enumerate(tab.c):
        rhs = y + h * sum(b * z for b, z in zip(tab.a_lower[i], f))
        A = matrix(t + c * h, a)
        f.append(jnp.linalg.solve(jnp.eye(y.size) - h * tab.a_diagonal[i + 1] * A, A @ rhs))
    return jnp.stack(f) * h


def advance(a, mode):
    term = diffrax.ODETerm(lambda t, y, k: matrix(t, k) @ y)
    solver = FixedIterKvaerno5(structure=((0, 1), ()), stages=mode, roll_chord=True)
    t, h, y = .12, .06, jnp.array([.35, .51])
    state = solver.init(term, t, t + h, y, a)
    value, err, dense, _, _ = solver.step(term, t, t + h, y, a, state, False)
    return dense['k'], value, err


def test_direct_stages_and_sensitivities():
    expected = lambda a: reference(.12, .06, jnp.array([.35, .51]), a)
    evaluate = lambda a: advance(a, 'direct')[0]
    jvp = lambda fn: jax.jvp(fn, (4.0,), (1.,))
    np.testing.assert_allclose(jvp(evaluate), jvp(expected), rtol=2e-12, atol=1e-14)


def test_matrix_retains_chord_iterations():
    for actual, expected in zip(advance(4., 'matrix'), advance(4., 'chord')):
        np.testing.assert_allclose(actual, expected, rtol=1.e-11, atol=1.e-13)


def test_coloring_covers_tail_and_quadrupole():
    tails = ((3, 12), (15, 23))
    colors, mask = coloring(24, tails)
    seeds = np.eye(max(colors) + 1)[colors]
    assert np.max(mask @ seeds) == 1
    rng = np.random.default_rng(21)
    A = jnp.asarray(mask * rng.normal(size=(24, 24)))
    J = compressed_jacobian(lambda y: A @ y, jnp.zeros(24), tails)
    np.testing.assert_array_equal(J, A)


def test_unknown_species_cannot_use_linear_solver():
    class Custom(species.ColdDarkMatter):
        pass

    with pytest.raises(ValueError, match="supported linear scalar"):
        Model(user_species=(Custom,), stage_mode="direct")


def test_stage_guard_checks_all_nodes():
    # Cross-block coupling vanishes at node 1 only.
    h = .02
    c1 = diffrax.Kvaerno5.tableau.c[0]
    term = diffrax.ODETerm(lambda t, y, args: -y + jnp.array([0., (t-c1*h)*y[2], 0.]))
    y = jnp.ones(3)
    for mode in ['matrix', 'direct']:
        solver = FixedIterKvaerno5(structure=((0,), ((1,), (2,))), stages=mode)
        init = solver.init(term, 0., h, y, None)
        _, _, _, violation, _ = solver.step(term, 0., h, y, None, init, False)
        assert float(violation) > 1.e-10
