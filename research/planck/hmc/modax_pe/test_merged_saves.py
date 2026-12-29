"""Compare a single moving-time correction to independent interval evaluations."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from . import events, merged_saves
from .evolution import Options
from .hierarchy import KEEP


def fixture(cols):
    # Includes repeated interior crossings and one, two, or three vanished late intervals.
    edges = np.array(
        [[-6] * 6, [-4, -3, -3, -2, 0, -4], [-3, -3, -1, 0, 0, -2], [-1, -2, 0, 0, 0, -2], [0] * 6],
        dtype=np.float64,
    )
    edges = tuple(jnp.asarray(np.broadcast_to(e, (cols, 2, 6))) for e in edges)
    rng = np.random.default_rng(1126)
    saves = rng.normal(size=(cols, 2, 11))
    saves[0] = np.linspace(-5.0, 0, 11)
    k = np.geomspace(0.02, 4, 6)
    u = rng.normal(size=(2, 11, 60))
    return edges, jnp.asarray(saves), jnp.asarray(k), jnp.asarray(u), rng


def intervals(edges, times):
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        lo, hi = a[0, ..., None], b[0, ..., None]
        yield (hi > lo) & (times >= lo) & ((times < hi) | (hi == 0))


def test_equal_crossings_and_today():
    edges, t, *_ = fixture(2)
    stamps = t[0, :, None, :]
    masks = jnp.stack(list(intervals(edges, stamps)))
    np.testing.assert_array_equal(masks.sum(0), 1)
    phase = merged_saves.regions(edges, stamps)
    np.testing.assert_array_equal(phase, masks.argmax(0))
    np.testing.assert_array_equal(phase[0, :, -1], [3, 3, 2, 1, 0, 3])


@pytest.mark.parametrize("cols", [2, 5])
@pytest.mark.parametrize("motion", [True, False])
def test_every_saved_column(cols, motion):
    edges, times, k, u, rng = fixture(cols)
    shape = cols, 2, 6, 11
    histories = jnp.asarray(rng.normal(size=(4, *shape, len(events.READ))))
    clocks = times if motion else jnp.zeros_like(times)
    stamps = times[0, :, None, :]
    masks = jnp.stack(list(intervals(edges, stamps)))
    # Poison padding. Inactive samples, including zero-duration regimes,
    # must never influence the merged state or its derivative.
    histories = jnp.where(masks[:, None, ..., None], histories, jnp.nan)
    ref = jnp.zeros((*shape, len(KEEP)), dtype=jnp.float64)
    for phase, (h, active) in enumerate(zip(histories, masks, strict=True)):
        old = events.moving_saves(h, k, u, clocks, phase)
        ref += jnp.where(active[None, ..., None], old, 0.0)

    @jax.jit
    def solve(history, active, t, n):
        def visit(carry, item):
            return merged_saves.add(carry, *item), None

        init = merged_saves.start(shape, history.dtype)
        final, _ = jax.lax.scan(visit, init, (history, active))
        return merged_saves.finish(final, k, u, t, n)

    result = solve(histories, masks, clocks, merged_saves.regions(edges, stamps))
    assert np.isfinite(result).all()
    np.testing.assert_array_equal(result[0], ref[0])
    np.testing.assert_allclose(result, ref, rtol=3e-14, atol=3e-12)


def test_synchronized_pairing(monkeypatch):
    from . import save_cost

    def fake(waves, batch, opts):
        def call(x):
            h = jnp.broadcast_to(x[None, :, :1, None, None], (5, batch, len(waves), 11, 2))
            h = h.at[2].add(0.25 if opts.merge_saves else 0.0)
            stats = jnp.zeros((batch, len(waves), 4), dtype=jnp.int32).at[..., 3].set(11)
            return h, stats, stats

        return call

    monkeypatch.setattr(save_cost, "solve", fake)
    rows = jnp.arange(8 * 6.0, dtype=jnp.float64).reshape(8, 6)
    report = save_cost.compare(rows, 4, lambda x: (x,), jnp.ones(3), Options())
    assert report["batch"] == 2
    assert len(report["paired_speedup"]) == 4
    for i, pair in enumerate(report["paired"]):
        assert list(pair["times_s"])[0] == ("merged" if i % 2 else "separate")
        assert pair["max_abs"] == [0, 0, 0.25, 0, 0]
        assert pair["relative_l2"][2] > 0

    with pytest.raises(ValueError):
        save_cost.compare(rows, 3, lambda x: (x,), jnp.ones(3), Options())


def test_invalid_configurations():
    with pytest.raises(ValueError):
        Options(aligned=False, merge_saves=True)
    with pytest.raises(ValueError):
        merged_saves.start((1, 2, 6, 11), jnp.float64)
    with pytest.raises(ValueError):
        merged_saves.regions((), None)
    with pytest.raises(ValueError):
        merged_saves.add(merged_saves.start((2, 2, 6, 11), jnp.float64), np.ones(1), np.ones(1))
