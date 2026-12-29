"""Require the continuous host queue to preserve complete split trajectories."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from score import make_force, pullback

from . import bridge, chain_groups, direct_hmc, kick_groups, split_hmc


def decode(q):
    # Nonlinear transform with a shear, nonzero shift and a nonconstant determinant.
    u = q.at[:, 4].add(0.25 * q[:, 3] ** 2)
    return u.at[:, 2].set(jnp.sinh(u[:, 2])), jnp.log(jnp.cosh(u[:, 2])), None, None


def score(x, c):
    p = -0.48 * jnp.sum(x * x, axis=1)
    a = -0.1 * jnp.sum(c[:, 0], axis=1)
    jump = -1.8 * (c[:, 1, 1] > 0.05)
    return jnp.stack((p, a, jump, -0.08 * jnp.sum(c[:, 1], axis=1)), 1)


class Guide:
    def kick(self, x, c):
        return jnp.zeros_like(x).at[:, 6].set(0.04), jnp.zeros_like(c).at[:, 1, 1].set(-0.12)


def solve(groups, kicks, adjoint, service=None, *, join_values=False, grid_kicks=False):
    z = jnp.arange(16 * 27, dtype=jnp.float64).reshape(16, 27) / 3100
    root = 0.79 * jnp.eye(27) + 0.017 * jnp.triu(jnp.ones((27, 27)))
    shift = 0.16 * jnp.sin(27 * z)
    center = -shift / 2
    size = len(z) // groups
    guide = Guide()
    proposal = make_force(score, guide)

    def background(u):
        return u * u, 2 * u

    def sky(a, factor):
        return a[:, None, :] * jnp.array([1.0, 0.5])[None, :, None] * factor

    if service:
        example = z[:size, :6]
        dual, _ = bridge.host_tree(background, example, ahead=service)
        value_example = z[: 2 * size, :6] if join_values else example
        primal, _ = bridge.host_tree(lambda x: x * x, value_example, ahead=service, endpoint=True)

    def joint(rows, factor, *, queue=(), contract=False):
        u = rows[:, :6]
        a, d = dual(u, *queue) if queue else background(u)
        c = sky(a, factor)
        jac = jnp.eye(6)[:, None, None, :] * sky(d, factor)[None]
        if contract:
            parts, gx, gc = proposal(rows, c)
            return c, parts, pullback(gx, gc, jac)
        return c, jac

    def value(u, factor, *, queue=()):
        return sky(primal(u, *queue) if queue else u * u, factor)

    def physical(q):
        return decode(q + shift)

    def final(q, b, f, t):
        u, ld = physical(q @ b.T)[:2]
        c = value(u[:, :6], t)
        return score(u, c), ld, u, c

    if service:
        orbit = kick_groups.interleave(
            center,
            shift,
            groups,
            decode,
            joint,
            value,
            score,
            lowe=guide,
            adjoint=adjoint,
            join_values=join_values,
            grid_kicks=grid_kicks,
        )
    else:
        force = direct_hmc.value_force(joint, score, physical, lowe=guide)
        if grid_kicks:
            force = split_hmc.grid_force(force)
        orbit = split_hmc.split(center, lambda q, b, f, t: force(q, b, f), final)
    fn = direct_hmc.block(None, steps=kicks, count=5, orbit=orbit)
    initial, ld = final(z, root, 0.9, 1.1)[:2]
    state = (jax.random.PRNGKey(2469), z, initial.sum(-1) + ld, jnp.zeros_like(z), initial)
    return jax.device_get(jax.jit(fn)(state, 0.33, root, 0.9, 1.1))


@pytest.mark.parametrize(
    "groups,kicks,adjoint,join_values",
    [
        (2, 1, False, False),
        (2, 2, False, False),
        (4, 3, True, False),
        (4, 2, True, True),
        (4, 1, False, True),
    ],
)
def test_interleaved_blocks(groups, kicks, adjoint, join_values):
    value_groups = groups // 2 if join_values else groups
    control = solve(groups, kicks, adjoint)
    with chain_groups.Ahead() as service:
        trial = solve(groups, kicks, adjoint, service, join_values=join_values)
        force, endpoint = service.counters
        assert force["calls"] == 5 * groups * kicks
        assert force["queued"] == force["calls"] - 5
        assert endpoint["queued"] == endpoint["calls"] == 5 * value_groups
        assert force["crossing"] == 5 * (kicks - 1)
        assert endpoint["crossing"] == 5
        assert service.pending is None
        report = {
            "chain_groups": groups,
            "value_groups": value_groups,
            "steps": kicks,
            "block": 5,
            "interleave": True,
            "host_counters": [endpoint, force],
            "series": [{"host": [endpoint, force]}],
        }
        verified = chain_groups.production_work(report)
        assert verified["prefetched_blocks"] == 1
        assert verified["endpoint"] == endpoint and verified["force"] == force
        report["interleave"] = False
        with pytest.raises(ValueError, match="Incomplete host schedule"):
            chain_groups.production_work(report)
        if kicks == 2:
            with chain_groups.Ahead() as synchronous:
                synchronous.configure(False)
                serial = solve(groups, kicks, adjoint, synchronous, join_values=join_values)
                assert synchronous.totals()["queued"] == 0
            for a, b in zip(jax.tree.leaves(trial), jax.tree.leaves(serial), strict=True):
                np.testing.assert_array_equal(a, b)
    assert np.any(trial[1]["accepted"]) and not np.all(trial[1]["accepted"])
    for a, b in zip(jax.tree.leaves(control), jax.tree.leaves(trial), strict=True):
        np.testing.assert_allclose(a, b, atol=5e-13, rtol=5e-13)


def test_cannot_prefetch_endpoint_without_binding(monkeypatch):
    monkeypatch.setattr(chain_groups, "io_callback", lambda f, s, *x, ordered: f(*x))
    x = np.ones((2, 6))
    with chain_groups.Ahead() as service:
        take = service.bind(lambda x: (x,), None)
        with pytest.raises(RuntimeError, match="before binding"):
            take(x, x, True, 0.0, True)
        service.bind(lambda x: (x,), None, endpoint=True)
        with pytest.raises(ValueError, match="Only one"):
            service.bind(lambda x: (x,), None, endpoint=True)


@pytest.mark.parametrize("joined", [False, True])
def test_only_interior_probes_are_discretized(joined):
    # An ordinary full-batch reference evaluates the force at rounded
    # queries and uses the unrounded endpoint in every Metropolis test.
    control = solve(4, 2, True, grid_kicks=True)
    with chain_groups.Ahead() as service:
        trial = solve(4, 2, True, service, join_values=joined, grid_kicks=True)
        assert service.pending is None
    for a, b in zip(jax.tree.leaves(control), jax.tree.leaves(trial), strict=True):
        np.testing.assert_allclose(a, b, atol=5e-13, rtol=5e-13)
    log = trial[1]
    shift = 0.16 * jnp.sin(27 * jnp.arange(16 * 27, dtype=jnp.float64).reshape(16, 27) / 3100)
    root = 0.79 * jnp.eye(27) + 0.017 * jnp.triu(jnp.ones((27, 27)))
    for step in range(3):
        position = log["position"][:, step]
        target = split_hmc.probe(position) if step < 2 else position
        raw = jax.vmap(lambda q: decode(q @ root.T + shift)[0])(target)
        np.testing.assert_allclose(log["trial"][:, step], raw, rtol=0, atol=2e-14)
        assert np.max(np.abs(position - split_hmc.probe(position))) > 1e-9


def test_grid_probe_has_no_sampler_state_or_gradient_side_effect():
    x = jnp.array([-1.5, -0.5, 0.5, 1.5], dtype=jnp.float64) / split_hmc.KICK_SCALE
    np.testing.assert_array_equal(split_hmc.probe(x) * split_hmc.KICK_SCALE, [-2, 0, 0, 2])
    with pytest.raises(ValueError, match="double precision"):
        split_hmc.probe(x.astype(jnp.float32))
    fn = split_hmc.grid_force(jax.grad(lambda y: jnp.sum(jnp.sin(y))))
    np.testing.assert_allclose(fn(x), np.cos(split_hmc.probe(x)), rtol=0, atol=1e-15)
