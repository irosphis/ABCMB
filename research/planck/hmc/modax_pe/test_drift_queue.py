"""Check direct Verlet with the exact CPU input consumed across drift boundaries."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from blackjax.mcmc.integrators import IntegratorState

from . import chain_groups, direct_hmc, drift_queue


def _decode(z):
    base = jnp.tanh(z)
    return base.at[:, 4].add(0.25 * base[:, 3]), jnp.log1p(-(base**2)).sum(-1)


def _project(x, matrix):
    c = jnp.einsum("ij,jkl->ikl", x, matrix)
    return c, jnp.broadcast_to(matrix[:, None], (6, len(x), 4, 5))


def _score(x, c):
    a, b, l, d = c.sum(-1).T
    return jnp.stack((-(a**2), -(b**2), jnp.floor(l * 6) * 0.1, -0.5 * (x**2).sum(-1) - d**2), -1)


@pytest.mark.parametrize("groups,steps", [(2, 2), (4, 3)])
def test_matches_verlet_and_exact_callback_rows(groups, steps):
    w = 2
    n = w * groups
    rng = np.random.default_rng(241)
    arrays = lambda *shape: jnp.asarray(rng.normal(size=shape) * 0.065)
    shift = arrays(n, 9)
    root = jnp.eye(9) + arrays(9, 9)
    q = arrays(n, 9)
    matrix = arrays(6, 4, 5)
    full = direct_hmc.column_force(
        _project, _score, lambda z: _decode(z + shift), retain_columns=True
    )
    ld, g, *_, columns = full(q, root, matrix)
    initial = IntegratorState(q, arrays(n, 9), ld, g)
    dt = jnp.asarray(0.14)
    step = direct_hmc.verlet(lambda z: full(z, root, matrix))
    control, raw = jax.lax.scan(lambda s, _: step(s, dt), initial, None, length=steps)
    expected = (control, raw, raw.pop("columns")[-1])

    received = []

    def cpu(x):
        received.append(x.copy())
        return x

    with chain_groups.Ahead() as ahead:
        host = ahead.bind(cpu, jax.ShapeDtypeStruct((w, 6), q.dtype))
        orbit = drift_queue.trajectory(host, _project, _decode, shift, _score, lowe=None, width=w)
        simulate = jax.jit(lambda s, h: orbit(s, h, steps, root, matrix, columns))
        actual = jax.block_until_ready(simulate(initial, dt))
        assert ahead.pending is None
        stats = ahead.totals()
        assert stats["calls"] == steps * groups
        assert stats["queued"] == steps * groups - 1
        assert stats["crossing"] == steps - 1
        np.testing.assert_array_equal(
            np.concatenate(received), np.asarray(actual[1]["trial"][:, :, :6]).reshape(-1, 6)
        )
        for a, b in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
            np.testing.assert_allclose(a, b, rtol=3e-13, atol=3e-13)
        back = jax.block_until_ready(simulate(actual[0], -dt))
        for a, b in zip(back[0], initial, strict=True):
            np.testing.assert_allclose(a, b, rtol=3e-13, atol=3e-13)
        ahead.configure(False)
        serial = jax.block_until_ready(simulate(initial, dt))
        for a, b in zip(jax.tree.leaves(actual), jax.tree.leaves(serial), strict=True):
            np.testing.assert_array_equal(a, b)


def test_multiround_cached_columns_and_seeded_decisions():
    n, width, steps, count = 8, 2, 3, 4
    rng = np.random.default_rng(1234)
    shift = jnp.asarray(rng.normal(size=(n, 9)) * 0.12)
    root = jnp.eye(9) + 0.03 * jnp.triu(jnp.ones((9, 9)))
    position = 0.1 * shift
    matrix = jnp.asarray(rng.normal(size=(6, 4, 5)) * 0.18)
    evaluate = direct_hmc.column_force(
        _project, _score, lambda z: _decode(z + shift), retain_columns=True
    )
    value, g, parts, _, _, c, cols = evaluate(position, root, matrix)
    state = (jax.random.PRNGKey(11), position, value, g, parts, c, jnp.array(0), cols)

    def retain(current, tail, endpoint, accepted, root, enabled, *, columns):
        c, iteration, old = tail
        new = jnp.where(accepted[:, None, None], endpoint, c)
        derivatives = jnp.where(accepted[None, :, None, None], columns, old)
        return (*current, new, iteration + 1, derivatives), {}

    def run(fn, queue=None):
        block = direct_hmc.block(fn, steps=steps, count=count, after=retain, drift_queue=queue)
        return jax.block_until_ready(jax.jit(block)(state, jnp.asarray(0.35), root, matrix))

    baseline = run(evaluate)
    with chain_groups.Ahead() as service:
        actor = service.bind(lambda x: x.copy(), jax.ShapeDtypeStruct((width, 6), shift.dtype))
        orbit = drift_queue.trajectory(
            actor, _project, _decode, shift, _score, lowe=None, width=width
        )
        shift_result = run(None, orbit)
        assert service.pending is None
        calls = service.totals()
        assert calls["calls"] == count * steps * n // width
        assert calls["queued"] == calls["calls"] - count
        assert calls["crossing"] == count * (steps - 1)
        assert 0 < shift_result[1]["accepted"].sum() < count * n
        for a, b in zip(jax.tree.leaves(baseline), jax.tree.leaves(shift_result), strict=True):
            np.testing.assert_allclose(a, b, rtol=2e-12, atol=2e-12)
