"""Shape and order of batched histories and diagnostic statistics."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from .thermal_device import grouped
from .thermal_device_replay import compare
from .thermal_values import producer


def test_batched_thermal_layout():
    def native(x, diff):
        assert not diff
        return (x[:, None, :], {"baryon": x[:, 0]}), None, None

    groups = grouped(native, 16)
    x = jnp.arange(16 * 6, dtype=jnp.float64).reshape(16, 6)
    (bg, params), d, p = groups(x)
    np.testing.assert_array_equal(bg, x.reshape(8, 2, 1, 6))
    np.testing.assert_array_equal(params["baryon"], x[:, 0].reshape(8, 2))
    assert d is p is None
    derivative = jax.jvp(groups, (x,), (jnp.ones_like(x),))[1][0][0]
    np.testing.assert_array_equal(derivative, np.ones(bg.shape))
    with pytest.raises(ValueError):
        grouped(native, 15)
    with pytest.raises(ValueError):
        groups(x[:8])
    model = SimpleNamespace(PE=SimpleNamespace(jac_structure=None), specs={"bbn_type": ""})
    with pytest.raises(ValueError, match="batched panel"):
        producer(model, "native", parallel=True)


def test_thermal_errors_and_switches():
    errors = {}
    a = np.array([1.0, -0.5, -0.3])
    b = np.array([-0.1, -0.5, -0.2])
    compare(errors, "cuts", a, b)
    compare(errors, "cuts", a, a)
    assert errors["cuts"] == dict(size=6, changed=2, scaled=0.55, max_abs=1.1, activation_changes=1)
    with pytest.raises(ArithmeticError):
        compare(errors, "cuts", a, np.full_like(a, np.nan))
