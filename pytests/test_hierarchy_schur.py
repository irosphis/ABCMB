"""Check rank-one elimination, including short tails, under jit and vmap."""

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
    hierarchy_apply,
    hierarchy_dropped,
    hierarchy_factor,
    hierarchy_layout,
)


@pytest.mark.parametrize(
    "n,tails",
    [
        (9, ((3, 8),)),
        (13, ((2, 5), (7, 12))),
        (103, ((7, 17), (20, 28), (31, 46), (49, 64), (67, 82), (85, 100))),
    ],
)
def test_compact_factors_and_derivatives(n, tails):
    rng = np.random.default_rng(36)
    keep = ~hierarchy_dropped(n, tails)
    M = jnp.asarray(np.eye(n) + 0.01 * rng.normal(size=(2, n, n)) * keep)
    b = jnp.asarray(rng.normal(size=(2, n)))
    dM = jnp.asarray(0.02 * rng.normal(size=(2, n, n)) * keep)
    db = jnp.asarray(rng.normal(size=(2, n)))

    def solve(A, r):
        return hierarchy_apply(hierarchy_factor(A, tails), r, tails)

    def evaluate(f):
        return jax.jvp(jax.vmap(f), (M, b), (dM, db))

    actual = jax.jit(lambda: evaluate(solve))()
    expected = evaluate(jnp.linalg.solve)
    np.testing.assert_allclose(actual, expected, atol=1.0e-12, rtol=1.0e-11)


def test_extra_coupling_guard():
    # A tail may only couple to its adjacent quadrupole.
    tails = ((3, 6),)
    M = -jnp.eye(7).at[4, 0].set(0.1)
    solver = FixedIterKvaerno5(structure=((0, 1, 2, 6), ((3, 4, 5),)), schur_tails=tails)
    y = jnp.ones(7)
    term = diffrax.ODETerm(lambda t, u, args: M @ u)
    st = solver.init(term, 0.0, 0.01, y, None)
    _, _, _, violation, _ = solver.step(term, 0.0, 0.01, y, None, st, False)
    assert violation > 1.0e-10


def test_no_unsafe_combination():
    with pytest.raises(ValueError, match="requires the full Jacobian"):
        Model(hierarchy_schur=True, compress_jacobian=True)
    with pytest.raises(ValueError, match="separated"):
        hierarchy_layout(8, ((1, 4), (4, 8)))
