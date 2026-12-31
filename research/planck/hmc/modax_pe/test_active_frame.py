"""Check volume, discontinuous-target decisions and a one-time warmup fit."""

import argparse
import json
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from blackjax.mcmc.integrators import IntegratorState
from dynamics import decide, refresh

from .active_frame import Frame, check, fit, freeze
from .endpoint_plan import check_frame
from .frame_replay import density
from .pilot_kicks import finish, propose


def test_prefix_repeated_points_and_shift(tmp_path):
    rng = np.random.default_rng(729)
    samples = rng.normal(size=(5, 12, 27))
    samples[1] = samples[0]
    origin = rng.normal(size=(12, 27))
    np.savez(tmp_path / "metric.npz", origin=origin)
    np.savez(tmp_path / "block_0000.npz", z=samples + origin)
    np.savez(tmp_path / "block_0001.npz", z=np.full_like(samples, np.nan))
    frame, record = freeze(tmp_path, 5, 5, 12)
    x = samples[:, :, :9].reshape(-1, 9)
    np.testing.assert_allclose(frame.center, x.mean(0), atol=1e-14)
    np.testing.assert_allclose(frame.factor @ frame.factor.T, np.cov(x.T), atol=1e-14)
    assert not np.any(np.triu(frame.factor, 1))
    report = dict(
        block=5,
        chains=12,
        pilot_kicks=True,
        pipeline_rounds=True,
        frame_rounds=5,
        warm_frame=record,
    )
    assert check(tmp_path, report, 5) == record
    with pytest.raises(ValueError, match="retained"):
        check(tmp_path, report, 4)
    record["center"][0] += 0.1
    (tmp_path / "summary.json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match="resumed"):
        freeze(tmp_path, 5, 5, 12, resume=tmp_path)
    with pytest.raises(ValueError, match="finite"):
        freeze(tmp_path, 10, 5, 12)
    with pytest.raises(ValueError, match="Singular"):
        fit(np.ones((3, 20, 9)))


@pytest.mark.parametrize(
    "rounds,mode,preview",
    [
        (65, "apply", None),
        (104, "apply", None),
        (64, "apply", "apply"),
        (64, "measure", None),
        (-8, "apply", None),
    ],
)
def test_only_fit_discarded_blocks(rounds, mode, preview):
    args = SimpleNamespace(
        warm_frame=rounds, blocks=48, pipeline_rounds=mode, pipeline_blocks=preview
    )
    with pytest.raises(SystemExit):
        check_frame(argparse.ArgumentParser(), args)


def test_reversible_nonsymmetric_force():
    n = 13
    rng = np.random.default_rng(914)
    frame = jax.device_put(fit(rng.normal(size=(9, 18, 9))))
    origin = jnp.linspace(-0.1, 0.2, n)[None]
    dt = 1.367

    def drive(z):
        return -z + 0.19 * jnp.sin(jnp.roll(z, 1, axis=-1))

    def orbit(joined):
        q, p = jnp.split(joined[None], 2, axis=1)
        start = IntegratorState(q, p, jnp.zeros(1), drive(q))
        y, v = propose(start, origin, dt, frame)
        end, _ = finish(y, v, origin, dt, (y, jnp.zeros(1), y, drive(y), y), frame)
        return jnp.concatenate((end.position[0], -end.momentum[0]))

    point = jnp.asarray(rng.normal(size=2 * n))
    trial = jax.jit(orbit)(point)
    np.testing.assert_allclose(jax.jit(orbit)(trial), point, atol=2e-13, rtol=0)
    x = np.asarray(point[:n])[None]
    y = np.asarray(trial[:n])[None]
    _, _, p, reverse = density(
        x[:, :9] - np.asarray(origin[:, :9]),
        y[:, :9] - np.asarray(origin[:, :9]),
        np.asarray(drive(x))[:, :9],
        np.asarray(drive(y))[:, :9],
        dt,
        Frame(*map(np.asarray, frame)),
    )
    np.testing.assert_allclose(p[0], point[n : n + 9], rtol=0, atol=2e-13)
    np.testing.assert_allclose(reverse[0], trial[n : n + 9], rtol=0, atol=2e-13)
    np.testing.assert_array_equal(trial[9:n], point[9:n])
    np.testing.assert_array_equal(-trial[n + 9 :], point[n + 9 :])
    jac = jax.jacfwd(orbit)(point)
    np.testing.assert_allclose(abs(np.linalg.det(jac)), 1.0, rtol=1e-13)


def test_fixed_frame_discontinuous_posterior():
    # A correlated Gaussian with three times more mass on one side
    # of the cut in its first local coordinate.
    b = jnp.eye(9).at[1, 0].set(0.6).at[2, 2].set(1.4)
    frame = Frame(jnp.arange(9) * 0.021, b, jnp.linalg.inv(b))
    origin = jnp.linspace(-0.03, 0.04, 48 * 9).reshape(48, 9)
    angle = jnp.pi / 2

    def score(x):
        u = (x - origin - frame.center) @ frame.inverse.T
        logp = -0.5 * jnp.sum(u**2, axis=-1) + jnp.log(3.0) * (u[:, 0] > 0)
        return logp, -u @ frame.inverse

    def step(carry, _):
        key, x = carry
        key, tests, state = refresh(key, x, *score(x))
        y, p = propose(state, origin, angle, frame)
        lp, g = score(y)
        trial, _ = finish(y, p, origin, angle, (lp[:, None], jnp.zeros_like(lp), y, g, y), frame)
        chosen, ok, prob, _ = decide(tests, state, trial)
        return (key, chosen.position), (chosen.position - origin, ok, prob)

    _, (x, ok, prob) = jax.jit(lambda key: jax.lax.scan(step, (key, origin), None, length=1088))(
        jax.random.PRNGKey(731)
    )
    assert set(np.round(np.asarray(prob[64:]), 4).ravel()) == {1.0, 0.3333}
    assert 0.73 < ok[64:].mean() < 0.77
    expected = frame.center + frame.factor[:, 0] * np.sqrt(2 / np.pi) / 2
    chain = np.asarray(x[64:]).mean(0)
    assert np.all(abs(chain.mean(0) - expected) < 5 * chain.std(0, ddof=1) / np.sqrt(len(chain)))
