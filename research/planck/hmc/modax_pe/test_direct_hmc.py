"""Regress the direct BlackJAX interface independently of CMB physics."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from .bridge import host_tree, spectrum
from .direct_hmc import block, value_force


def model(example):
    @jax.jit
    def host(u):
        return dict(values=jnp.sin(u), slopes=jnp.cos(u), flags=jnp.asarray([1, 2], jnp.int32))

    background, info = host_tree(host, example[:, :6])
    assert info == dict(leaves=3, buffers=2, bytes=200)

    def joint(u, matrix):
        terms = background(u)
        sky = (terms["values"] @ matrix) * terms["flags"]
        jac = jnp.einsum("bd,de,e->dbe", terms["slopes"], matrix, terms["flags"])
        return sky, jac

    def decode(z):
        return z, -0.07 * jnp.sum(z * z, axis=-1), None, None

    def score(x, c):
        # Give the lookup term a smooth dependence too. This catches any
        # accidental contribution to the momentum kick even away from bins.
        return jnp.stack(
            (
                -0.5 * c[:, 0] ** 2,
                -0.1 * (c[:, 1] - x[:, 6]) ** 2,
                0.75 * jnp.sign(c[:, 1]) + 2.0 * c[:, 0],
                -0.5 * jnp.sum(x * x, axis=1),
            ),
            axis=-1,
        )

    return joint, score, decode


def fixture():
    z = jnp.array(
        [[-0.2, 0.3, 0.1, 0.07, 0.2, -0.3, 0.14], [0.1, 0.4, 0.2, -0.2, 0.1, 0.22, -0.05]]
    )
    root = jnp.eye(7).at[1, 3].set(0.4).at[6, 0].set(0.8)
    matrix = jnp.arange(12).reshape(6, 2) / 12.0
    return z, root, matrix


@pytest.mark.parametrize("wrapper", [False, True])
def test_joint_derivative_and_scan(wrapper):
    if wrapper:
        pytest.importorskip("modax")
    z, root, matrix = fixture()
    joint, score, decode = model(z)
    fn = value_force(joint, score, decode, independent=wrapper)
    value, grad, parts, ld, _, _ = jax.jit(fn)(z, root, matrix)

    def exact(pos):
        x, j, *_ = decode(pos @ root.T)
        c = (jnp.sin(x[:, :6]) @ matrix) * jnp.array([1.0, 2.0])
        terms = score(x, c)
        smooth = terms[:, 0] + terms[:, 1] + terms[:, 3] + j
        return jnp.sum(smooth), (terms.sum(-1) + j, terms, j)

    (_, ref), der = jax.value_and_grad(exact, has_aux=True)(z)
    for a, b in zip((value, parts, ld), ref, strict=True):
        np.testing.assert_allclose(a, b, atol=1.0e-13)
    np.testing.assert_allclose(grad, der, atol=1.0e-13)
    state = (jax.random.PRNGKey(3), z, value, grad, parts)
    move = jax.jit(block(fn, steps=3, count=5))
    end, log = move(state, 0.23, root, matrix)
    from .replay_direct import trace

    info = trace(
        dict(
            z=np.asarray(z),
            force=np.asarray(grad),
            parts=np.asarray(parts),
            ld=np.asarray(ld),
            value=np.asarray(value),
        ),
        [dict(jax.device_get(log), x=np.asarray(log["z"] @ root.T))],
        0.23,
        3,
        lambda q: tuple(map(np.asarray, decode(q @ root.T)[:2])),
    )
    assert info["decisions"] == 10
    assert info["acceptances"] == int(log["accepted"].sum())
    assert sum(info["effect_of_including_lowE"].values()) == info["changed_without_lowE"]
    diffs = np.diff(np.concatenate((z[None], log["z"])), axis=0)
    np.testing.assert_allclose(info["mean_squared_jump_in_z"], np.mean(np.sum(diffs**2, axis=-1)))
    previous_e = np.concatenate((parts[None, :, 2], log["retained"][:-1, :, 2]), axis=0)
    jumps = log["parts"][:, -1, :, 2] - previous_e
    np.testing.assert_allclose(info["lowE_change_rms"], np.sqrt(np.mean(jumps**2)))
    smooth = log["delta"] - jumps
    np.testing.assert_allclose(
        info["smooth_log_ratio_rms"], np.sqrt(np.mean(smooth**2)), atol=1e-12
    )
    # Independent, explicit updates and a reconstruction of each MH ratio.
    current = z
    previous = value
    force = grad
    for i in range(5):
        q = current
        p = log["p0"][i]
        g = force
        for step in range(3):
            p = p + 0.115 * g
            q = q + 0.23 * p
            (_, raw), g = jax.value_and_grad(exact, has_aux=True)(q)
            p = p + 0.115 * g
            np.testing.assert_allclose(log["position"][i, step], q, atol=1.0e-12)
            np.testing.assert_allclose(log["parts"][i, step], raw[1], atol=1.0e-12)
            np.testing.assert_allclose(log["force"][i, step], g, atol=1.0e-12)
        delta = raw[0] - previous + 0.5 * jnp.sum(log["p0"][i] ** 2 - p**2, axis=-1)
        np.testing.assert_allclose(log["delta"][i], delta, atol=1.0e-12)
        take = log["accepted"][i]
        current = jnp.where(take[:, None], q, current)
        previous = jnp.where(take, raw[0], previous)
        force = jnp.where(take[:, None], g, force)
    np.testing.assert_allclose(end[1], current, atol=1.0e-12)
    np.testing.assert_allclose(end[2], previous, atol=1.0e-12)
    np.testing.assert_allclose(end[3], force, atol=1.0e-12)
    assert np.any(log["accepted"]) and not np.all(log["accepted"])


def test_rejects_inconsistent_shapes():
    z, root, matrix = fixture()
    tree, _ = host_tree(lambda a: (a, a + 1.0), z)
    with pytest.raises(ValueError, match="batch"):
        tree(z[:1])
    wrong = spectrum(lambda x: (x, x[None]), independent=False)
    with pytest.raises(ValueError, match="Jacobian"):
        jax.jvp(wrong, (z,), (z,))
    with pytest.raises(ValueError):
        block(lambda x: x, steps=0, count=3)


def test_two_force_scan_uses_only_endpoint_values():
    # Give the internal nodes a deliberately wrong energy and a position-only
    # force with a nonzero curl. Check both proposal directions independently.
    from .replay_direct import trace

    z, root, matrix = fixture()
    joint, score, decode = model(z)
    fn = value_force(joint, score, decode, independent=False)

    def internal(q, r, m):
        v, g, c, j, x, s = fn(q, r, m)
        delta = 0.11 * q[:, 1]
        return v + 700.0, g.at[:, 0].add(delta), c.at[:, 0].add(700.0), j, x, s

    v, g, c, ld, *_ = fn(z, root, matrix)
    key = jax.random.PRNGKey(73)
    state = (key, z, v, g, c)
    dt, steps, count = 0.23, 3, 8
    run = jax.jit(block(fn, steps=steps, count=count, interior=internal))
    end, log = run(state, dt, root, matrix)
    assert np.all(np.asarray(log["parts"][:, :-1, :, 0]) > 600.0)
    assert np.all(np.asarray(log["parts"][:, -1, :, 0]) < 1.0)

    def physical(q):
        return tuple(map(np.asarray, decode(q @ root.T)[:2]))

    info = trace(
        dict(
            z=np.asarray(z),
            force=np.asarray(g),
            parts=np.asarray(c),
            ld=np.asarray(ld),
            value=np.asarray(v),
        ),
        [dict(jax.device_get(log), x=physical(log["z"])[0])],
        dt,
        73,
        physical,
    )
    assert info["decisions"] == count * len(z)
    # Reverse the raw Verlet orbit, even for rejected candidates.
    pos = z
    for i in range(count):
        t = log["position"][i, -1]
        p = -log["p1"][i]
        back_force = fn(t, root, matrix)[1]
        for j in range(steps):
            p = p + 0.5 * dt * back_force
            t = t + dt * p
            back_force = (fn if j == steps - 1 else internal)(t, root, matrix)[1]
            p = p + 0.5 * dt * back_force
        np.testing.assert_allclose(t, pos, rtol=1.0e-11, atol=1.0e-11)
        np.testing.assert_allclose(-p, log["p0"][i], rtol=1.0e-11, atol=1.0e-11)
        pos = log["z"][i]
    value, force, parts, *_ = fn(end[1], root, matrix)
    for got, wanted in zip(end[2:], (value, force, parts), strict=True):
        np.testing.assert_allclose(got, wanted, rtol=1.0e-11, atol=1.0e-11)
    with pytest.raises(ValueError):
        block(fn, steps=1, count=1, interior=internal)


@pytest.mark.parametrize("independent", [False, True])
def test_secant_only_changes_the_kick(independent):
    """The score still uses the bin value. Both EE and calibration respond."""
    from lowe_force import LowEForce

    if independent:
        pytest.importorskip("modax")

    z, root, _ = fixture()
    guide = LowEForce(np.arange(10, dtype=float)[None, :] ** 2, np.ones(1), 2, 6)

    def decode(q):
        return q.at[:, 6].add(1.1), jnp.zeros(len(q)), None, None

    def joint(x):
        c = jnp.zeros((len(x), 4, 5)).at[:, 1, 2].set(4.0 + x[:, 0])
        j = jnp.zeros((6, *c.shape)).at[0, :, 1, 2].set(1)
        return c, j

    def score(x, c):
        v = c[:, 1, 2] / x[:, 6] ** 2
        terms = jnp.zeros((len(x), 4)).at[:, 2].set(jnp.floor(v) ** 2)
        return terms.at[:, 0].set(-0.5 * jnp.sum(x * x, axis=-1))

    expected = value_force(joint, score, decode, independent=independent)
    guided = value_force(joint, score, decode, independent=independent, lowe=guide)
    a = jax.jit(expected)(z, root)
    b = jax.jit(guided)(z, root)
    for k in (0, 2, 3, 4, 5):
        np.testing.assert_allclose(a[k], b[k], rtol=1e-13, atol=1e-13)
    x = b[4]
    v = (4 + x[:, 0]) / x[:, 6] ** 2
    s = 2 * jnp.floor(v)
    assert (v > 1).all() and (v < 8).all()
    delta = jnp.zeros_like(x).at[:, 0].set(s / x[:, 6] ** 2).at[:, 6].set(-2 * s * v / x[:, 6])
    np.testing.assert_allclose(b[1] - a[1], delta @ root, rtol=1e-13, atol=1e-13)


def test_fp64_replay_checks_rejected_endpoints_and_internal_sentinels(tmp_path):
    from .interior import verify

    q = np.arange(4 * 3 * 2 * 2, dtype=float).reshape(4, 3, 2, 2) / 7
    r = jnp.eye(2)
    mask = np.array([[True, True], [False, True], [True, False], [False, False]])
    scores = np.zeros((4, 3, 2, 4))
    scores[:, :2, :, 2] = 8
    np.savez(
        tmp_path / "block_0000.npz", trial=q, position=q, force=-q, accepted=mask, parts=scores
    )
    report = dict(blocks=1, block=4, steps=3)

    def physical(x):
        return x, 0, jnp.ones_like(x), jnp.zeros_like(x)

    def staged(x):
        return None, None, None, None, jnp.zeros((2, 4)), -x

    samples = verify(tmp_path, report, staged, physical, r)["entries"]
    assert len(samples) == 6
    assert [s["accepted"] for s in samples if s["endpoint"]] == mask.tolist()
    for s in samples:
        assert s["force_rel"] == [0.0, 0.0]
        assert s["delta_parts"][0][2] == (0 if s["endpoint"] else 8.0)


@pytest.mark.parametrize("steps", [1, 3])
def test_same_executable_reverse_includes_rejected_and_internal_states(steps, tmp_path):
    from .roundtrip import audit, instrument

    z, root, matrix = fixture()
    joint, score, decode = model(z)
    fn = value_force(joint, score, decode, independent=False)

    def internal(q, r, m):
        v, g, c, j, x, s = fn(q, r, m)
        return v + 700.0, g.at[:, 0].add(0.37), c.at[:, 0].add(700.0), j, x, s

    v, g, c, *_ = fn(z, root, matrix)
    start = (jax.random.PRNGKey(41), z, v, g, c)
    dt, count = 1.13, 7
    scan = block(fn, steps=steps, count=count, interior=internal if steps > 1 else None)
    raw = jax.jit(scan)(start, dt, root, matrix)
    checked, disabled = instrument(scan, start, count)
    run = jax.jit(checked).lower(start, dt, root, matrix, disabled).compile()
    end, log = run(start, dt, root, matrix, disabled)
    for a, b in zip(jax.tree.leaves(raw), jax.tree.leaves((end, log)), strict=True):
        np.testing.assert_allclose(a, b, rtol=1.0e-11, atol=1.0e-11)
    result = audit(tmp_path, run, start, dt, (root, matrix, disabled), log)
    assert result["paths"] == len(z) * count
    assert result["rejected"] > 0
    for name in ("max_position", "max_momentum", "max_orbit", "max_log_ratio", "max_component"):
        assert result[name] < 1.0e-10
    with np.load(tmp_path / "reverse.npz", allow_pickle=False) as f:
        np.testing.assert_array_equal(f["p0"], -log["p1"])


@pytest.mark.parametrize("secant", [False, True])
def test_column_force_matches_modax_in_an_entire_scan(secant):
    from .direct_hmc import column_force

    pytest.importorskip("modax")
    z, root, matrix = fixture()
    base, score, decode = model(z)

    def joint(rows, m, offset):
        c, jac = base(rows, m)
        return (c + offset)[:, None], jac[:, :, None]

    def likelihood(rows, sky):
        return score(rows, sky[:, 0])

    class Secant:
        def kick(self, rows, c):
            return jnp.zeros_like(rows).at[:, 6].set(0.09 * c[:, 0, 1]), -0.2 * c

    lowe = Secant() if secant else None
    functions = [
        builder(joint, likelihood, decode, lowe=lowe) for builder in (value_force, column_force)
    ]
    pair = []
    for f in functions:
        context = (root, matrix, jnp.array([0.32, -0.17]))
        start = jax.jit(f)(z, *context)
        value, gradient, parts = start[:3]
        state = (jax.random.PRNGKey(323), z, value, gradient, parts)
        end, log = jax.jit(block(f, steps=3, count=5))(state, 0.17, *context)
        pair.append((start, end, log))
    for a, b in zip(*map(jax.tree.leaves, pair), strict=True):
        np.testing.assert_allclose(a, b, rtol=2e-13, atol=2e-13)
    with pytest.raises(ValueError, match="six independent"):
        column_force(base, score, decode)(z, root, matrix)
