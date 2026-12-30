"""Check both scan orders against the same BlackJAX innovations and discontinuous target."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from . import direct_hmc, round_pipeline
from .chain_groups import Ahead, evaluate, production_work
from .conditional_step import bind
from .pilot_kicks import fixed_pullback, refreshed, scored, symmetric
from .roundtrip import instrument, reverse


def fixture(n, seed, count, linear, request, *, raw=False):
    d = 13
    root = jnp.eye(d) * 0.94 + jnp.tril(jnp.ones((d, d)), -1) * 0.009
    shift = jnp.linspace(-0.3, 0.1, n * d).reshape(n, d)
    origin = jnp.linalg.solve(root, -shift.T).T

    def decode(x):
        return x, -0.05 * jnp.sum(x**2, axis=1), None, None

    def score(x, c):
        y = c[:, 0, 2]
        high = -0.5 * jnp.sum(x**2, axis=1) - 0.23 * (x[:, 11] - y) ** 2
        return jnp.stack((high, -0.2 * y * y, -1.1 * (y > 0), jnp.zeros_like(high)), axis=-1)

    def physical(q):
        return decode(q + shift)

    def sky(x):
        y = x[:, 0] - 0.37 * jnp.cos(x[:, 1])
        return jnp.zeros((len(x), 4, 6)).at[:, 0, 2].set(y)

    def projection(x):
        c = sky(x)
        return (c, 1 + 0.05 * x[:, 0]) if linear else c

    def value(x, table, *, queue):
        return projection(request(x, *queue))

    def fg(keys, x, c, parts):
        noise = jax.vmap(lambda k: jax.random.normal(k, (5,), dtype=x.dtype))(keys)
        y = x.at[:, 9:].set(noise[:, 1:])
        candidate = score(y, c)
        delta = candidate.sum(-1) - parts.sum(-1)
        accept = noise[:, 0] > 0.1
        return y, candidate, accept, delta, delta, jnp.ones(len(x)), jnp.ones(len(x), dtype=bool)

    after = bind(fg, seed, shift, lambda x, xp: x, decode)
    template = jnp.zeros((6, 4, 6)).at[0, 0, 2].set(0.8)
    center = None
    if linear:
        center = jnp.zeros(6)
        template = jnp.stack([template] + [0.04 * template] * 6)
    kick = fixed_pullback(physical, score, center=center)

    def endpoint(q, b, table):
        x = physical(q @ b.T)[0]
        if raw and table is not None:
            c = evaluate(
                x, request, lambda rows, background: projection(background), 2, prefetch=True
            )
        else:
            c = projection(x)
        return scored(kick, q, b, c, template)

    z = jnp.zeros_like(shift)
    terms, ld, _, g, c = endpoint(z, root, None)[:5]
    state = jax.random.PRNGKey(seed), z, terms.sum(-1) + ld, g, terms, c, jnp.asarray(33, jnp.int32)
    regular = direct_hmc.block(
        None,
        steps=1,
        count=count,
        orbit=symmetric(origin, endpoint),
        after=refreshed(after, kick, template),
    )
    queued = round_pipeline.block(
        count, shift, origin, decode, score, None, after, template, center, value
    )
    ref, disabled = instrument(regular, state, count)
    alt, _ = instrument(queued, state, count)

    if raw:
        return regular, alt, state, root, disabled

    def run(f):
        jitted = jax.jit(f)
        return lambda carry, mode: jax.block_until_ready(
            jitted(carry, jnp.array(1.24), root, (), mode)
        )

    return run(ref), run(alt), state, disabled


def compare(left, right):
    assert jax.tree.structure(left) == jax.tree.structure(right)
    for a, b in zip(jax.tree.leaves(left), jax.tree.leaves(right), strict=True):
        if a.dtype.kind in "biu":
            np.testing.assert_array_equal(a, b)
        else:
            np.testing.assert_allclose(a, b, atol=1.0e-11, rtol=1.0e-11)


@pytest.mark.parametrize(
    "count,n,linear", [(1, 16, False), (5, 8, True), (8, 32, False), (8, 64, True)]
)
def test_updates_and_reverse(count, n, linear):
    with Ahead() as ahead:
        spec = jax.ShapeDtypeStruct((n // 2, 6), jnp.float64)
        calls = []

        def submit(x):
            calls.append(np.asarray(x).copy())
            return x

        request = ahead.bind(submit, spec, endpoint=True)
        old, new, state, normal = fixture(n, 711, count, linear, request)
        for _ in range(2):
            a = old(state, normal)
            b = new(state, normal)
            compare(a, b)
            changes = round_pipeline.differences(a, b)
            assert (
                changes["changed_hmc"]
                == changes["changed_foreground"]
                == changes["changed_lowe"]
                == 0
            )
            assert b[1]["fg_valid"].all()
            if linear:
                np.testing.assert_allclose(
                    b[1]["radial_scale"], 1 + 0.05 * b[1]["trial"][..., 0], atol=1.0e-13
                )
            assert b[0][-1] == state[-1] + count and ahead.pending is None
            np.testing.assert_allclose(
                np.stack(calls[-2 * count :]),
                np.asarray(b[1]["trial"][:, 0, :, :6]).reshape(2 * count, n // 2, 6),
                rtol=0,
                atol=1e-14,
            )
            assert b[1]["accepted"].any() and not b[1]["accepted"].all()
            state = b[0]
        diagnostic = reverse(b[1])
        compare(old(state, diagnostic), new(state, diagnostic))
        assert ahead.pending is None
        measured = ahead.totals()
        assert len(calls) == measured["calls"] == 6 * count
        assert measured["crossing"] == 3 * (count - 1)
        assert measured["queued"] == 3 * (2 * count - 1)


def test_queue_boundary_counters():
    d = dict(calls=16, queued=15, crossing=7, ready=10, crossing_ready=4)
    m = dict(
        chain_groups=4,
        value_groups=2,
        pilot_kicks=True,
        pipeline_rounds=True,
        pilot_bank={"replayed": True},
        prefetch=True,
        steps=1,
        block=8,
        host_counters=[d],
        series=[dict(host=[d])],
    )
    result = production_work(m)
    assert result["endpoint"] == d and not result["force"]["calls"]
    d.update(queued=16, crossing=8)
    with pytest.raises(ValueError, match="schedule"):
        production_work(m)


def test_same_board_postcheck_is_outside_the_chain():
    from .run_direct import compile_call

    with Ahead() as ahead:
        spec = jax.ShapeDtypeStruct((4, 6), jnp.float64)
        request = ahead.bind(lambda rows: rows, spec, endpoint=True)
        control, alt, start, root, disabled = fixture(8, 4311, 2, True, request, raw=True)
        dt = jnp.array(0.91)
        args = (root, (), disabled)
        runner, _ = compile_call(alt, (start, dt, *args))
        before, trace = jax.block_until_ready(runner(start, dt, *args))
        assert ahead.pending is None
        stats = round_pipeline.compare(
            runner, control, 2, start, before, dt, args, compile_call, ahead.counters
        )
        assert [p["order"] for p in stats["pairs"]] == [
            ("rounds", "pipeline"),
            ("pipeline", "rounds"),
        ]
        for pair in stats["pairs"]:
            assert pair["speedup"] > 0 and pair["differences"]["changed_hmc"] == 0
            assert pair["differences"]["absolute"]["logp"] < 1.0e-10
        compare((before, trace), runner(start, dt, *args))
        assert ahead.pending is None
