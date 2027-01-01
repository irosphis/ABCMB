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


def test_balanced_three_way_comparison():
    from itertools import permutations
    from .thermal_device_replay import order, run

    assert order(0, True) == (0, 1, 2)
    assert sorted(order(i, True) for i in range(1, 13)) == sorted(list(permutations(range(3))) * 2)
    with pytest.raises(ValueError, match="complete cycles"):
        run(None, None, groups=7, compare_saves=True)


def test_vector_workers_keep_the_packed_pair_order():
    from .thermal_workers import split_groups

    x = jnp.arange(16 * 6, dtype=jnp.float64).reshape(16, 6)

    def batch(rows):
        return rows.reshape(-1, 2, 6), {"tau": rows[:, 3].reshape(-1, 2)}, None

    result = split_groups(batch, 16, 2)(x)
    np.testing.assert_array_equal(result[0].reshape(-1, 6), x)
    np.testing.assert_array_equal(result[1]["tau"].reshape(-1), x[:, 3])
    assert result[2] is None
    with pytest.raises(ValueError):
        split_groups(batch, 16, 3)
    with pytest.raises(ValueError):
        split_groups(batch, 16, 2)(x[:8])


@pytest.mark.parametrize("bounded", [False, True])
@pytest.mark.parametrize("rodas", [False, True])
def test_full_callback_supplies_the_original_layout(monkeypatch, bounded, rodas):
    from . import thermal_device, thermal_workers

    def build(model, width, *, parallel_saves, thermal_rodas):
        assert thermal_rodas is rodas
        assert width == 8 and parallel_saves
        return grouped(lambda x, diff: ((x, x[:, 1].astype(jnp.int32)), None, None), width)

    monkeypatch.setattr(thermal_device, "build", build)
    x = jnp.arange(16 * 6, dtype=jnp.float64).reshape(16, 6)
    callback, layout = thermal_workers.parallel_background(
        None, x, split=False, bounded=bounded, thermal_rodas=rodas
    )

    # Invoke the same pure callback twice inside one compiled program.
    def body(_, q):
        (u, v), a, b = callback(q)
        assert a is None and b is None
        return None, (u.reshape(-1, 6), v.reshape(-1))

    (u, v) = jax.jit(lambda z: jax.lax.scan(body, None, z)[1])(jnp.stack((x, x + 7.0)))
    np.testing.assert_array_equal(u, jnp.stack((x, x + 7.0)))
    np.testing.assert_array_equal(v, u[:, :, 1])
    assert layout["buffers"] == 2 and layout["leaves"] == 2
