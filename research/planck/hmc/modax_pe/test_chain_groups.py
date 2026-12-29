"""Verify binding, chain order, cotangents and a compiled fixed-length sampler."""

from contextlib import nullcontext

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from . import bridge, chain_groups, direct_hmc, split_hmc


def operators(y, groups, prefetch):
    def compute(x):
        return (x * x, 2 * x, jnp.ones(len(x), dtype=jnp.int32))

    host, _ = bridge.host_tree(compute, y[: len(y) // groups, :6], ahead=prefetch)
    coeff = jnp.arange(1, 5, dtype=y.dtype) / 8

    def project(rows, data):
        q, d, valid = data
        sky = q[:, None, :] * coeff[None, :, None] * valid[:, None, None]
        jac = (
            jnp.eye(6, dtype=y.dtype)[:, None, None, :]
            * d[None, :, None, :]
            * coeff[None, None, :, None]
        )
        return sky, jac

    def joint(rows):
        return chain_groups.evaluate(
            rows, host, project, groups, prefetch=prefetch is not None, columns=True
        )

    def value(rows):
        return chain_groups.evaluate(
            rows, host, lambda x, h: project(x, h)[0], groups, prefetch=prefetch is not None
        )

    return joint, value


def sampler(groups, prefetch):
    key = jax.random.PRNGKey(73928)
    start = jnp.arange(16 * 27, dtype=jnp.float64).reshape(16, 27) / 1000
    root = jnp.eye(27, dtype=start.dtype)
    joint, value = operators(start, groups, prefetch)

    def decode(z):
        return z, jnp.zeros(len(z)), None, None

    def score(x, c):
        a = -0.5 * jnp.sum(x * x, axis=1)
        b = -0.1 * jnp.sum(c, axis=(1, 2))
        jump = -1.2 * (c[:, 1, 0] > 0.025)
        return jnp.stack((a, b, jump, jnp.zeros_like(a)), 1)

    kick = direct_hmc.value_force(joint, score, decode, independent=True)

    def endpoint(q, m):
        x = q @ m.T
        c = value(x[:, :6])
        return score(x, c), jnp.zeros(len(x)), x, c

    orbit = split_hmc.split(jnp.zeros_like(start), kick, endpoint)
    raw = direct_hmc.block(None, steps=2, count=5, orbit=orbit)
    initial = score(start, jax.jit(value)(start[:, :6]))
    carry = (key, start, initial.sum(-1), jnp.zeros_like(start), initial)
    inputs = (carry, jnp.array(0.42), root)
    run = jax.jit(raw).lower(*inputs).compile()
    return jax.device_get(run(*inputs))


@pytest.mark.parametrize("groups,queued", [(2, False), (2, True), (4, True)])
def test_same_compiled_hmc(groups, queued):
    reference = sampler(1, None)
    with chain_groups.Ahead() if queued else nullcontext() as service:
        got = sampler(groups, service)
        if queued:
            (stats,) = service.counters
            # One first score, five orbits with two kicks and one endpoint.
            assert stats["calls"] == groups * 16
            assert stats["queued"] == (groups - 1) * 16
            assert service.pending is None
    assert np.any(got[1]["accepted"]) and not np.all(got[1]["accepted"])
    for x, y in zip(jax.tree.leaves(reference), jax.tree.leaves(got), strict=True):
        np.testing.assert_allclose(x, y, atol=5e-14, rtol=5e-14)


def test_columns_and_contracted_batches():
    y = jnp.arange(8 * 6, dtype=jnp.float64).reshape(8, 6)
    with chain_groups.Ahead() as service:
        joint, _ = operators(y, 4, service)
        c, j = jax.jit(joint)(y)
        ungrouped, _ = operators(y, 1, None)
        a, b = ungrouped(y)
        np.testing.assert_array_equal(a, c)
        np.testing.assert_array_equal(b, j)
        host, _ = bridge.host_tree(lambda x: x, y[:2], ahead=service)

        def full(x):
            def per_group(x, prepared):
                return prepared[:, None, :], x[:, :4], x * 2

            return chain_groups.evaluate(x, host, per_group, 4, prefetch=True)

        x, r, g = jax.jit(full)(y)
        np.testing.assert_array_equal(x[:, 0, :], y)
        np.testing.assert_array_equal(r, y[:, :4])
        np.testing.assert_array_equal(g, y * 2)


def test_ready_between_calls():
    import threading

    with chain_groups.Ahead() as service:
        current = jnp.zeros((2, 6))
        called = threading.Event()

        def source(x):
            if x[0, 0] > 0:
                called.set()
            return (x,)

        dispatch = service.bind(source, (jax.ShapeDtypeStruct(current.shape, current.dtype),))
        output = dispatch(current, current + 1, True, 0.0)
        jax.block_until_ready(output)
        assert called.wait(3)
        assert service.pending[1].tobytes() != np.asarray(current).tobytes()
        got = dispatch(current + 1, current, False, 0.0)
        np.testing.assert_array_equal(got[0], current + 1)
        assert service.pending is None


@pytest.mark.parametrize("mode", ["sign", "dtype", "shape", "producer"])
def test_reject_wrong_group(monkeypatch, mode):
    # Drive the exact same host code synchronously without poisoning a JAX
    # effect token with the expected callback failure.
    monkeypatch.setattr(chain_groups, "io_callback", lambda f, s, *x, ordered: f(*x))
    with chain_groups.Ahead() as service:
        dispatch = service.bind(lambda x: (x,), None)
        y = np.zeros((2, 6))
        dispatch(y, y, True, 0.0)
        with pytest.raises(RuntimeError, match="drained"):
            service.configure(False)
        if mode == "producer":
            dispatch = service.bind(lambda x: (x,), None)
        now = dict(sign=-y, dtype=y.astype("f"), shape=y.reshape(3, 4)).get(mode, y)
        with pytest.raises(RuntimeError, match="out of order"):
            dispatch(now, y, False, 0.0)


def test_timing_switch_inside_one_executable():
    y = jnp.arange(8 * 6, dtype=jnp.float64).reshape(8, 6)
    with chain_groups.Ahead() as service:
        joint, _ = operators(y, 4, service)
        compiled = jax.jit(joint).lower(y).compile()
        jax.block_until_ready(compiled(y))
        pairs = chain_groups.compare_schedule(service, compiled, [y + 1, y + 2])
        assert pairs["used"] == service.enabled
        assert list(pairs["pairs"][0])[0] == "serial"
        assert list(pairs["pairs"][1])[0] == "prefetch"
        for p in pairs["pairs"]:
            assert p["serial"]["queued"] == 0
            assert p["prefetch"]["queued"] == 3
            assert p["prefetch"]["calls"] == p["serial"]["calls"] == 4
