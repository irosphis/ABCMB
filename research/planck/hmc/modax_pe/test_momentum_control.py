"""Verify that only a conditional estimator changes, including on a discontinuous target."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from blackjax.mcmc.integrators import IntegratorState
from dynamics import decide, refresh

from .momentum_control import analyze, terms


def test_exact_gaussian_quarter_turn():
    rng = np.random.default_rng(8)
    factor = np.tril(rng.normal(size=(6, 6)))
    momentum = rng.normal(size=(7, 11, 6))
    old = rng.normal(size=momentum.shape)
    center = np.arange(6) / 7
    y = center + momentum @ factor.T
    conditional, controlled = terms(old, y, np.ones(y.shape[:2]), momentum, factor)
    np.testing.assert_allclose(conditional, y, atol=1e-14)
    np.testing.assert_allclose(controlled, np.broadcast_to(center, y.shape), atol=1e-14)


def test_discontinuous_target_and_real_blackjax_decisions():
    # A density jump of three at zero in the first of six Gaussian coordinates.
    # The quarter turn under the Gaussian reference makes an independent
    # proposal. The true energy difference still includes the entire jump.
    def state(x, p):
        lp = -jnp.sum(x**2, axis=-1) / 2 + (x[:, 0] > 0) * jnp.log(3.0)
        return IntegratorState(x, p, lp, -x)

    def step(carry, _):
        key, x = carry
        key, tests, first = refresh(key, x, state(x, x).logdensity, -x)
        trial = first.momentum
        result, a, prob, delta = decide(tests, first, state(trial, -x))
        _, est = terms(x, trial, prob, trial, jnp.eye(6))
        return (key, result.position), (result.position, trial, a, prob, delta, est)

    with jax.enable_x64():
        init = (jax.random.PRNGKey(4187), jnp.zeros((64, 6), dtype=jnp.float64))
        _, out = jax.jit(lambda seed: jax.lax.scan(step, seed, None, length=576))(init)
    x, trial, a, prob, delta, est = map(np.asarray, out)
    expected = np.array([0.5 * np.sqrt(2.0 / np.pi), 0, 0, 0, 0, 0])
    burn = 64
    assert 0.72 < a.mean() < 0.78
    assert set(np.round(prob, 4).ravel()) == {1.0, 0.3333}
    result = analyze(
        x[burn:],
        x[burn - 1],
        trial[burn:],
        prob[burn:],
        a[burn:],
        delta[burn:],
        trial[burn:],
        np.eye(6),
    )
    for j, v in enumerate(result.values()):
        assert abs(v["controlled_mean"] - expected[j]) < 5 * v["controlled_chain_mcse"]
        assert abs(v["raw_mean"] - expected[j]) < 5 * v["raw_chain_mcse"]
        assert v["controlled_mean"] == pytest.approx(est[burn:, :, j].mean(), abs=1e-13)
        assert abs(v["paired_change_z"]) < 5
    # A post-proposal censor or a changed probability cannot enter the reduction.
    with pytest.raises(AssertionError):
        analyze(
            x[burn:],
            x[burn - 1],
            trial[burn:],
            prob[burn:] / 2,
            a[burn:],
            delta[burn:],
            trial[burn:],
            np.eye(6),
        )
    with pytest.raises(AssertionError):
        analyze(
            x[burn:],
            x[burn - 1],
            trial[burn:],
            prob[burn:],
            ~a[burn:],
            delta[burn:],
            trial[burn:],
            np.eye(6),
        )


def test_nonfinite_or_nontriangular_factor_fails():
    inputs = np.zeros((32, 8, 6))
    p = np.ones(inputs.shape[:-1])
    for bad in (np.full((6, 6), np.nan), np.eye(6) + 0.03):
        with pytest.raises(ValueError):
            analyze(inputs, inputs[0], inputs, p, p.astype(bool), 0 * p, inputs, bad)
