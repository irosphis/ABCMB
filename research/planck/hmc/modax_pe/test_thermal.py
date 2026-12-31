"""Guards for the pre-reionization directional calculation."""

import jax
import jax.numpy as jnp
import pytest

from .thermal import inputs


def test_late_seed():
    pars = {"h": jnp.ones(2), "tau_reion": jnp.ones(2)}
    dots = {"tau_reion": jnp.eye(4)[:, 3:4] * jnp.ones(2), "h": jnp.eye(4)[:, 2:3] * jnp.ones(2)}
    p, dp, ok = jax.jit(inputs)(pars, dots)
    assert ok and list(p) == ["h"] and dp["h"].shape == (3, 2)
    dots["h"] = dots["h"].at[-1, 1].set(1.0e-15)
    assert not jax.jit(inputs)(pars, dots)[2]
    with pytest.raises(ValueError):
        inputs({"h": pars["h"]}, {"h": dots["h"]})


def test_packed_order_and_errors():
    from .thermal import matched
    import numpy as np

    calls, log = [], []

    def sample(k):
        def call(y):
            calls.append(k)
            return (y + k * 1.0e-12, np.array([False]))

        return call

    for _ in range(2):
        result = matched(sample(0), sample(1), np.ones(4), log)
        assert result[0][0] > 1.0 and log[-1]["max_scaled_delta"] < 1.0e-11
    assert calls == [0, 1, 1, 0]
    with pytest.raises(ArithmeticError):
        matched(sample(0), sample(1.0e8), np.ones(4), log)
    with pytest.raises(ArithmeticError):
        matched(sample(0), sample(np.nan), np.ones(4), log)


def test_parallel_thermal_requires_delayed_external_force():
    from boltzmann import stages

    for options in ({}, {"external_ode": True}, {"late_tau": True}):
        with pytest.raises(ValueError, match="Parallel thermal phases"):
            stages(None, parallel_phases=True, **options)
