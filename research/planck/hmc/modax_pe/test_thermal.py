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
