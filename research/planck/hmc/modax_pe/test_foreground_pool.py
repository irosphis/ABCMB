"""Finite-law and normal-conditioning tests for the Plik mean estimators."""

from itertools import product
import numpy as np
import pytest
import jax
import jax.numpy as jnp
from scipy.stats import truncnorm

from .foreground_audit import ACTIVE, FREE, SELECTED, chosen, linear, means
from .foreground_pool import average


def test_exact_labeled_sample_expectation():
    # The fourth slot represents a proposal outside the allowed region.
    proposal = np.array([0.13, 0.37, 0.23, 0.27])
    states = np.full((4, 18), 1.0)
    states[:, 0] = [1.0, 4.0, 9.0, 0.0]
    states[:, 2] = [4.0, 1.0, 9.0, 0.0]
    states[:, 1] = [0.4, 0.01, 0.3, 1.0]
    states[:, 8] = [400.0, 80.0, 180.0, np.nan]
    weights = proposal[:3] / np.sqrt(states[:3, 0] * states[:3, 2])
    target = weights / weights.sum()
    sample = np.asarray(list(product(range(3), range(4), range(4), range(4))))
    old = states[sample[:, 0]]
    pool = states[sample[:, 1:]]
    pmf = target[sample[:, 0]] * proposal[sample[:, 1:]].prod(1)
    valid = sample[:, 1:] != 3
    output = np.asarray(jax.jit(average)(jnp.array(old), jnp.array(pool), jnp.array(valid)))
    np.testing.assert_allclose(pmf @ output, target @ states[:3], rtol=1e-12)
    for n in range(4):
        keep = valid.sum(1) == n
        np.testing.assert_allclose(
            (pmf[keep] @ output[keep]) / pmf[keep].sum(), target @ states[:3], rtol=1e-12
        )
    np.testing.assert_array_equal(output[~valid.any(1)], old[~valid.any(1)])


def test_correlated_conditional_against_schur_complement():
    rng = np.random.default_rng(113)
    basis = rng.normal(size=(18, 18))
    h = basis @ basis.T + np.eye(18)
    x = np.ones((1, 27))
    x[0, 9:12] = [4, 0.3, 2]
    mean = linear(x) + 0.7
    mean[0, 8] = -0.1
    m = means(np.linalg.cholesky(h)[None], mean, x)[0]
    marginal = h[np.ix_(ACTIVE, ACTIVE)] - h[np.ix_(ACTIVE, FREE)] @ np.linalg.solve(
        h[np.ix_(FREE, FREE)], h[np.ix_(FREE, ACTIVE)]
    )
    delta = (linear(x) - mean)[0, ACTIVE]
    expected = mean[0, FREE] - np.linalg.solve(
        h[np.ix_(FREE, FREE)], h[np.ix_(FREE, ACTIVE)] @ delta
    )
    np.testing.assert_allclose(m[np.isin(SELECTED, FREE)], expected, rtol=1e-12)
    for i, high in [(1, np.sqrt(8)), (3, 10), (4, 400)]:
        sigma = marginal[i, i] ** -0.5
        loc = linear(x)[0, ACTIVE[i]] - (marginal[i] @ delta) * sigma**2
        t = truncnorm.mean(-loc / sigma, (high - loc) / sigma, loc=loc, scale=sigma)
        np.testing.assert_allclose(
            m[SELECTED == ACTIVE[i]], t / (high if i == 1 else 1), atol=2.0e-11
        )


def test_selected_candidate_must_be_unique():
    rng = np.random.default_rng(92)
    z = rng.normal(size=(2, 18))
    noise = rng.normal(size=(2, 18, 5))
    target = ((noise[:, :, 2] - z / 2) * z).sum(1)
    chol = np.tile(np.eye(18), (2, 1, 1))
    valid = np.array([True, True])
    index, _, _ = chosen(chol, z, noise, target, valid)
    np.testing.assert_array_equal(index, [2, 2])
    noise[:, :, 1] = noise[:, :, 2]
    with pytest.raises(ArithmeticError):
        chosen(chol, z, noise, target, valid)


@pytest.mark.parametrize("empty", [False, True])
def test_optional_record_uses_the_same_draw_and_transition(empty):
    from foreground import candidates
    from .multiple_try import select

    key, draw_key = jax.random.split(jax.random.PRNGKey(208))
    old = jnp.ones(18)
    mean, chol = old, jnp.eye(18) * 4.0
    lo = jnp.zeros(18)
    hi = jnp.full(18, 0.01 if empty else 1.7)
    count = 21
    args = (key, draw_key, old, mean, chol, lo, hi)
    plain = jax.jit(lambda *a: select(*a, count))(*args)
    recorded = jax.jit(lambda *a: select(*a, count, record_means=True))(*args)
    draws, valid = candidates(draw_key, mean, chol, lo, hi, count)
    assert bool(valid.any()) == (not empty)
    for a, b in zip(plain[:3], recorded[:3], strict=True):
        np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(plain[3], recorded[3][:2])
    np.testing.assert_allclose(recorded[3][2:], average(old, draws, valid), rtol=1e-13)
