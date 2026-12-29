"""Test the nested split independently of CMB discretization."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from score import make_force

from . import bridge, chain_groups, direct_hmc, kick_groups, replay_direct, roundtrip, split_hmc
from .test_kick_groups import Guide
from .timescale import half_angles, inner_orbit


def decode(q):
    """Mix optical depth into amplitude and bound an input as in the Planck transform."""
    u = q.at[:, 4].add(0.06 * q[:, 3] ** 2)
    return u.at[:, 2].set(jnp.tanh(u[:, 2])), -2 * jnp.log(jnp.cosh(u[:, 2])), None, None


def score(x, c):
    # The spectral cotangent varies during each fast trajectory.
    calibrated = c[:, 0] * (1 + 0.2 * x[:, 6, None])
    high = -0.031 * jnp.sum((x[:, :6] - calibrated) ** 2, 1)
    low = -0.05 * jnp.sum(c[:, 1], 1)
    jump = -0.9 * (calibrated[:, 1] > 0.03)
    prior = -0.48 * jnp.sum(x**2, 1)
    return jnp.stack((high, low, jump, prior), 1)


def sky(u, factor):
    return u[:, None, :] * jnp.array([1.0, 0.5])[None, :, None] * factor


def linearize(x, factor):
    return sky(x * x, factor), jnp.eye(6)[:, None, None, :] * sky(2 * x, factor)[None]


@pytest.mark.parametrize("steps,count,grid", [(1, 4, True), (2, 3, False)])
def test_nested_scan_matches_independent_substep_forces(steps, count, grid):
    rows, groups, moves = 16, 4, 3
    z = jnp.arange(rows * 27, dtype=jnp.float64).reshape(rows, 27) / 1750
    root = 0.77 * jnp.eye(27) + 0.016 * jnp.tril(jnp.ones((27, 27)))
    shift = 0.17 * jnp.sin(24 * z)
    center = -shift / 2
    seed, dt = 34813, 0.86
    force_factor, endpoint_factor = 0.92, 1.1
    guide = Guide()

    def physical(u):
        return decode(u @ root.T + shift)[:2]

    x, ld = physical(z)
    initial = score(x, sky(x[:, :6] ** 2, endpoint_factor))
    lp = initial.sum(-1) + ld
    state = (jax.random.PRNGKey(seed), z, lp, jnp.zeros_like(z), initial)
    with chain_groups.Ahead() as host:
        dual, _ = bridge.host_tree(lambda v: (v**2, 2 * v), x[:4, :6], ahead=host)
        value, _ = bridge.host_tree(lambda v: v**2, x[:8, :6], ahead=host, endpoint=True)

        def joint(u, f, *, queue):
            a, d = dual(u, *queue)
            return sky(a, f), jnp.eye(6)[:, None, None, :] * sky(d, f)[None]

        def endpoint(u, f, *, queue):
            return sky(value(u, *queue), f)

        orbit = kick_groups.interleave(
            center,
            shift,
            groups,
            decode,
            joint,
            endpoint,
            score,
            lowe=guide,
            join_values=True,
            grid_kicks=grid,
            inner_steps=count,
        )
        kernel = direct_hmc.block(None, steps=steps, count=moves, orbit=orbit)
        fn, disabled = roundtrip.instrument(kernel, state, moves)
        fn = jax.jit(fn)
        inputs = (state, dt, root, force_factor, endpoint_factor)
        _, record = jax.device_get(fn(*inputs, disabled))
        force, target = host.counters
        assert force["calls"] == groups * steps * moves
        assert target["calls"] == 2 * moves
        assert host.pending is None
        _, backward = jax.device_get(fn(*inputs, roundtrip.reverse(record)))
        assert force["calls"] == 2 * groups * steps * moves
        assert target["calls"] == 4 * moves
        assert host.pending is None
    np.testing.assert_allclose(
        record["position"][:, -2::-1], backward["position"][:, :-1], rtol=0, atol=2e-13
    )
    np.testing.assert_allclose(record["p0"], -backward["p1"], rtol=0, atol=2e-13)
    np.testing.assert_allclose(record["delta"], -backward["delta"], rtol=0, atol=2e-12)

    # This deliberately recomputes the full sky on every substep, with the
    # independent JAX VJP of the complete coordinate and spectrum function.
    oracle = direct_hmc.value_force(linearize, score, lambda u: decode(u + shift), lowe=guide)
    query = jnp.asarray(record["position"][:, :-1]).reshape(-1, rows, 27)
    if grid:
        query = split_hmc.probe(query)
    _, g, parts, _, _, c = jax.jit(jax.vmap(lambda u: oracle(u, root, force_factor)))(query)
    for key, expected in (("force", g), ("parts", parts), ("c", c)):
        np.testing.assert_allclose(
            record[key][:, :-1].reshape(expected.shape), expected, rtol=2e-13, atol=2e-13
        )
    record["x"] = np.asarray(jax.vmap(lambda u: physical(u)[0])(record["z"]))
    counts = replay_direct.trace(
        dict(z=z, force=state[3], parts=initial, value=lp, ld=ld),
        [record],
        dt,
        seed,
        physical,
        origin=np.asarray(center),
        kick_scale=split_hmc.KICK_SCALE if grid else None,
        inner_steps=count,
    )
    assert counts["decisions"] == rows * moves
    assert counts["errors"]["ratio"] < 1e-11
    assert 0 < counts["acceptances"] < rows * moves


def test_volume_and_unsafe_metric():
    origin = jnp.zeros((1, 7))
    h, count = 0.9, 3
    half = half_angles(h, count, 7)
    evaluate = make_force(score, Guide())

    def apply(ab, metric):
        q, p = split_hmc.rotate(*ab.reshape(2, 1, 7), origin, half)
        x = decode(q @ metric.T)[0]
        c, jac = linearize(x[:, :6], 1.3)
        end, _ = inner_orbit(
            q, p, x, origin, origin, metric, h, count, c, jac, decode, evaluate, grid_kicks=False
        )
        return jnp.concatenate(split_hmc.rotate(*end, origin, half), axis=1).ravel()

    ab = jnp.linspace(-0.23, 0.54, 14)
    good = jnp.eye(7).at[6, 1].set(0.41)
    volume = jnp.linalg.det(jax.jacfwd(apply)(ab, good))
    np.testing.assert_allclose(volume, 1.0, rtol=0, atol=2e-13)
    assert not jnp.isfinite(apply(ab, good.at[0, 6].set(1e-6))).all()


def test_pilot_and_scan_use_different_contractions():
    from .run_split import force_layout

    def select(inner_steps=1, joined=True, grouped=False, adjoint=False):
        return force_layout(
            inner_steps=inner_steps, join_values=joined, group_pullback=grouped, adjoint_sky=adjoint
        )

    # The compiled pilot must never differentiate through all 16 rows.
    assert select(4) == select(4, grouped=True) == (True, False)
    assert select() == select(grouped=True) == (True, True)
    assert select(joined=False) == (False, False)
    assert select(adjoint=True) == (False, True)
    with pytest.raises(ValueError):
        select(2, joined=False)
    with pytest.raises(ValueError):
        select(2, adjoint=True)
    with pytest.raises(ValueError):
        select(grouped=True, adjoint=True)
