"""The joint solve preserves the row order, including the columns of a Jacobian."""

import jax.numpy as jnp
import numpy as np
import pytest

from .compare_wide import contrast, load
from .wide import archive, block, join


def test_platform_never_queries_pool_stats(monkeypatch):
    from . import wide

    def unavailable():
        raise AssertionError("The platform allocator bypasses the JAX memory pool")

    monkeypatch.setenv("XLA_PYTHON_CLIENT_ALLOCATOR", "platform")
    monkeypatch.setattr(wide.jax, "devices", unavailable)
    assert wide.allocator_peak() is None


def test_batches_and_history_selection():
    ids = jnp.arange(4, dtype=jnp.int8)
    rows = jnp.repeat(ids[:, None], 27, 1)
    seen = []

    def prepare(x, dual):
        assert not dual
        return (x[None, :, 0],), (x[:, 0],)

    def evolve(indices):
        seen.append(indices.shape)
        counters = jnp.zeros((4, 200, 4), dtype=jnp.int32).at[..., 3].set(500)
        return jnp.broadcast_to(indices[:, :, None, None, None], (1, 4, 200, 500, 25)), counters

    def project(x, h, t, bg):
        np.testing.assert_array_equal(h[0, :, 1, -1, 3], x[:, 0])
        np.testing.assert_array_equal(bg, t[0])
        return {"parts": x[:, :4]}

    data, t = block(rows, False, prepare, evolve, project)
    assert seen == [(1, 4)]
    assert all(t.devices() == rows.devices() for t in data.values())
    np.testing.assert_array_equal(np.asarray(data["stats"])[..., 3], 500)
    np.testing.assert_array_equal(data["rows"], rows)
    np.testing.assert_array_equal(data["parts"][:, 0], ids)
    assert t["history_bytes"] == 4 * 200 * 500 * 25

    def pair(start):
        x = jnp.arange(start, start + 2)
        return dict(c=x, jac=jnp.stack([x, -x]))

    joined = join([pair(0), pair(2)])
    np.testing.assert_array_equal(joined["c"], ids)
    np.testing.assert_array_equal(joined["jac"], np.stack([ids, -ids]))
    with pytest.raises(ValueError, match="even"):
        block(rows[:3], False, prepare, evolve, project)


def test_on_disk_blocks_are_after_the_solve(tmp_path):
    x = np.arange(16 * 27).reshape(16, 27)
    expected = dict(rows=x, stats=x[:, :4], jac=np.stack([x * i for i in range(6)]))
    archive(tmp_path, "dual_16", expected)
    actual = load(tmp_path, "dual_16", 16)
    for k, v in expected.items():
        np.testing.assert_array_equal(actual[k], v)


def test_contrasts_preserve_column_order():
    def case(n):
        return dict(
            rows=np.arange(n * 27).reshape(n, 27),
            parts=np.zeros((n, 4)),
            grad=np.ones((n, 27)),
            jac=np.zeros((6, n, 4, 2509)),
            c=np.ones((n, 4, 2509)),
            stats=np.zeros((n, 200, 4)),
        )

    x, y = case(2), case(4)
    y["jac"][:, 3] = 100.0
    y["grad"][1, 0] += 1.0
    y["parts"][0, 2] = 0.1
    diff = contrast(x, y, np.ones(27))
    assert diff["changed_lowE"] == 1
    assert diff["max_abs_sky_jacobian"] == 0.0
    np.testing.assert_allclose(diff["rel_norm_physical_force"], [0.0, 1 / np.sqrt(6.0)])
    with pytest.raises(AssertionError):
        contrast(x, dict(y, rows=y["rows"][::-1]), np.ones(27))


def test_measure_exact_launch_layout_once():
    import jax

    from .wide import instrument

    profile = {}
    run = instrument(jax.jit(lambda x, y: (x + y, y - x)), profile)
    x = jnp.zeros((5, 8, 3), dtype=jnp.float32)
    y = jnp.ones_like(x)
    a, b = run(x, y)
    np.testing.assert_array_equal(a, y)
    np.testing.assert_array_equal(b, y)
    layout = profile.copy()
    if layout["xla_bytes"] is not None:
        assert layout["xla_bytes"]["argument_size_in_bytes"] == x.nbytes + y.nbytes
    a, b = run(y, x)
    np.testing.assert_array_equal(a, y)
    np.testing.assert_array_equal(b, -y)
    assert profile == layout
