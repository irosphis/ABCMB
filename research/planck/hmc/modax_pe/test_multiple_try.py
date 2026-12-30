"""Detailed balance with forbidden proposals, replay and an imperfect selection weight."""

from itertools import product

import jax
import numpy as np
import pytest

from .conditional_replay import pool_identity
from .multiple_try import choose


def test_finite_law_full_target_and_reverse_selection():
    # The fourth proposal is forbidden. The target/proposal ratio is deliberately
    # different from the Plik selection weight. This catches relying on cancellation.
    rows = np.array([[1.0, 0.5, 1.0], [0.25, 0.6, 1.0], [2.0, 0.2, 8.0], [-1.0, 0.3, 0.0]])
    q = np.array([0.35, 0.15, 0.25, 0.25])
    pi = np.array([0.61, 0.29, 0.10])
    weights = np.array([1.0, 2.0, 0.25, 0.0])
    records = []
    matrix = np.zeros((3, 3))
    for old in range(3):
        for indices in product(range(4), repeat=3):
            ids = np.asarray(indices)
            prob = q[ids].prod()
            mass = weights[ids].sum()
            if mass == 0:
                matrix[old, old] += prob
                continue
            left = 0
            for chosen, w in zip(ids, weights[ids], strict=True):
                if w == 0:
                    continue
                draw = (left + w / 2) / mass
                records.append((old, ids, chosen, prob * w / mass, draw, left, mass - w))
                left += w
    old, ids, chosen, prob, pick, left, rest = map(np.array, zip(*records, strict=True))
    actual, count, balance, audit = jax.jit(jax.vmap(choose))(rows[old], rows[ids], ids < 3, pick)
    np.testing.assert_array_equal(actual, rows[chosen])
    np.testing.assert_array_equal(count, (ids < 3).sum(1))
    np.testing.assert_allclose(audit, np.stack([rest, left], axis=-1), atol=1e-14)
    delta = np.log(pi[chosen] / pi[old]) + np.log(q[old] / q[chosen]) + np.asarray(balance)
    accept = np.exp(np.minimum(delta, 0))
    np.add.at(matrix, (old, chosen), prob * accept)
    np.add.at(matrix, (old, old), prob * (1 - accept))
    np.testing.assert_allclose(matrix.sum(1), 1, rtol=1e-13)
    flux = matrix * pi[:, None]
    np.testing.assert_allclose(flux, flux.T, rtol=1e-13)
    # Dropping the pool factor really does break invariance on this example.
    assert np.max(abs(balance)) > 1


def test_empty_and_singleton_pools_and_tampering():
    x = np.array([0.25, 0.1, 1.0])
    y = np.array([1.0, 0.3, 1.0])
    values = np.stack((x, y, np.array([-1.0, -1.0, -1.0])))
    run = jax.jit(choose)
    for mask, expected in (([0, 0, 0], x), ([0, 1, 0], y)):
        selected, number, delta, record = run(x, values, np.array(mask, bool), 0.3)
        np.testing.assert_array_equal(selected, expected)
        assert number == sum(mask) and delta == 0
        np.testing.assert_array_equal(record, np.zeros(2))
    selected, number, delta, record = run(x, values, np.array([1, 1, 0], bool), 0.9)
    old = np.concatenate((np.zeros(9), x))[None]
    new = np.concatenate((np.zeros(9), selected))[None]
    ref = pool_identity(old, new, np.array([number]), np.asarray(record)[None], np.array([0.9]))
    np.testing.assert_allclose(ref[0], np.log(0.5) + delta, atol=1e-14)
    for changed, draw in (([2.0, 2.0], 0.2), ([1.0, 2.0], 0.92), ([0.0, 0.0], 0.9)):
        with pytest.raises(ValueError):
            pool_identity(old, new, np.array([number]), np.array([changed]), np.array([draw]))
