"""Fast CPU checks. Physical and GPU checks have separate commands in README.md."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from . import events
from .compare import spectra
from .hierarchy import N


def test_scales():
    pytest.importorskip("modax")
    from .reader import scales

    waves = np.array([0.001, 0.01, 0.2, 0.9])
    factor, weights = scales(waves, 2)
    abs_ = np.array([1.0e-10, 1.0e-10, 1.0e-6, 1.0e-5])
    rel = np.array([1.0e-5, 1.0e-5, 1.0e-4, 1.0e-3])
    assert weights.shape == (8, N)
    for val in (0.0, 1.0e-10, 1.0, 1.0e4):
        found = weights[::2, 0] * factor / (1.0e-6 + 1.0e-4 * factor * val)
        np.testing.assert_allclose(found, 1.0 / (abs_ + rel * val), rtol=1.0e-14)
    np.testing.assert_array_equal(weights[::2], weights[1::2])


def test_implicit_clock():
    if not jax.config.x64_enabled:
        pytest.skip("Requires JAX_ENABLE_X64=true")
    rate = 64
    t = (np.arange(20 * rate + 12) - 3) / rate - 20.0
    # A linear clock has an exact root and a nontrivial parameter derivative.
    values = jnp.array(np.stack((21.0 + t, 2.0 + 0.12 * t)))[:, None, :, None]
    grid = events.hermite_nodes(values, rate)
    k = jnp.array([1.0, 2.0, 3.0, 5.0])
    actual = np.asarray(events.crossing(grid, k, 30.0, rate))
    target = np.minimum(30.0 / np.asarray(k) - 21.0, 0.0)
    np.testing.assert_allclose(actual[0, 0], target, atol=5.0e-13)
    np.testing.assert_allclose(
        actual[1, 0], np.where(target == 0.0, 0.0, -2.0 - 0.12 * target), atol=5.0e-12
    )


def test_moving_boundary_sign(monkeypatch):
    if not jax.config.x64_enabled:
        pytest.skip("Requires JAX_ENABLE_X64=true")
    # y'=r_L y before b(x) and r_R y afterwards. Recover dy/dx at a moving save.
    k = jnp.array([1.0])
    rates = (0.74, -1.36)
    monkeypatch.setattr(events, "sample", lambda *args: None)
    monkeypatch.setattr(events, "field", lambda y, k, u, phase: rates[phase] * y)
    x = 0.29
    start = jnp.array([0.2, 0.35])[:, None, None]
    switch = jnp.array([0.63, -0.2])[:, None, None]
    end = jnp.array([1.04, 0.52])[:, None, None]
    state = jnp.array([x * x, 2 * x])[:, None, None, None]
    for phase, (left, right) in enumerate(((start, switch), (switch, end))):
        inside = events.translate(state, k, left, None, 64, phase, -1.0)
        inside *= jnp.exp(rates[phase] * (right[0, 0, 0] - left[0, 0, 0]))
        state = events.translate(inside, k, right, None, 64, phase, 1.0)

    def analytic(q):
        a = 0.2 + 0.35 * (q - x)
        b = 0.63 - 0.2 * (q - x)
        c = 1.04 + 0.52 * (q - x)
        return q * q * jnp.exp(rates[0] * (b - a) + rates[1] * (c - b))

    np.testing.assert_allclose(
        np.asarray(state[:, 0, 0, 0]), jax.value_and_grad(analytic)(x), atol=1.0e-14
    )


def test_physical_columns():
    pytest.importorskip("modax")
    if not jax.config.x64_enabled:
        pytest.skip("Requires JAX_ENABLE_X64=true")
    from .sensitivity import physical_solution

    calls = []

    def evaluate(a, b):
        calls.append(a.shape[0])
        return jnp.concatenate(((b[0] + jnp.sin(a[0]))[None], b[1:] + jnp.cos(a[0]) * a[1:]))

    def encode(x):
        return x * x, x.sum(-1, keepdims=True)

    def truth(x):
        a, b = encode(x)
        return b + jnp.sin(a)

    x = jnp.arange(8, dtype=jnp.float64).reshape(2, 4) / 10.0
    fn = physical_solution(encode, evaluate, single_width=4)
    expected = jax.jacrev(truth)(x)
    result = jax.jit(jax.jacrev(fn))(x)
    np.testing.assert_allclose(result, expected, atol=1.0e-14)
    assert calls and set(calls) == {5}
    vec = jnp.ones_like(x)
    np.testing.assert_allclose(
        jax.jvp(fn, (x,), (vec,))[1], jax.jvp(truth, (x,), (vec,))[1], atol=1e-14
    )
    np.testing.assert_allclose(jax.jit(jax.jacfwd(fn))(x), expected, atol=1.0e-14)
    np.testing.assert_allclose(
        jax.jit(jax.grad(lambda v: fn(v).sum()))(x), expected.sum((0, 1)), atol=1.0e-14
    )


def test_absolute_te_at_a_zero():
    a = np.zeros((1, 4, 2509))
    b = a.copy()
    b[0, 3, 99] = 0.2
    change = spectra(a, b)
    assert change["ell_at_max"][0][3] == 99
    assert change["relative_l2_Dl"][0][3] is None
    assert change["max_abs_Dl"][0][3] == pytest.approx(0.2 * 99 * 100 / (2 * np.pi))
