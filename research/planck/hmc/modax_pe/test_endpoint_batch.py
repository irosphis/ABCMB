"""Exercise the two launch geometries and the retained-state data boundary."""

import jax.numpy as jnp
import numpy as np
import pytest

from . import endpoint_batch as driver
from .endpoint_resolution import widths


def test_wide_and_serial_groups_keep_chain_identity(monkeypatch):
    def solve(k, n, options, value_ffi):
        def run(table, t, initial):
            assert table.shape[1] == n
            h = table + initial * t
            stats = jnp.broadcast_to(jnp.array([0, 320, 8, 500]), (n, len(k), 4))
            return h, stats, None

        return run

    monkeypatch.setattr(driver, "solve", solve)
    rng = np.random.default_rng(93833)
    p = tuple(jnp.asarray(rng.normal(size=(1, 16, 10, 8, 3))) for _ in range(3))
    a, b = driver.physical_kernel(np.arange(10), 16, None, object())
    measure = [driver.compare_width(i, p, dict(wide=a, two=b)) for i in range(6)]
    summary = widths([dict(d, order=list(d["order"])) for d in measure])
    assert summary["max_abs_history"] == summary["changed_counters"] == 0
    assert summary["paired_ratio"] > 0
    with pytest.raises(ValueError):
        widths(measure[:5])

    def bad(*x):
        h, s = b(*x)
        return h, s.at[0, 0, 0].set(1)

    with pytest.raises(ArithmeticError):
        driver.compare_width(2, p, dict(wide=a, two=bad))


def test_status_and_normalization():
    predicted = np.zeros((16, 4, 2509))
    parts = np.ones((16, 4))
    stats = np.tile([0, 350, 10, 500], (16, 200, 1))
    data = dict(c=predicted, parts=parts, stats=stats)
    assert driver.checked_result(data, parts) == [0.0] * 4
    with pytest.raises(AssertionError):
        driver.checked_result(data, parts + 1)
    stats[0, 0, 3] = 499
    with pytest.raises(ArithmeticError):
        driver.checked_result(data, parts)
    stats[0, 0, 3] = 500
    predicted[-1, -1, -1] = np.nan
    with pytest.raises(ArithmeticError):
        driver.checked_result(data, parts)


def test_physical_input_axes(tmp_path):
    src = np.arange(32, dtype=np.uint8)
    x = np.ones((48, 16, 27))
    d = np.zeros((48, 16, 4))
    ids = np.arange(129, 506, 8)
    file = tmp_path / "input.npz"
    np.savez(file, rows=x, recorded=d, ids=ids, source=src)
    got, _, _, digest = driver.read(file)
    assert digest == src.tobytes().hex()
    np.testing.assert_array_equal(x, got)
    np.savez(file, rows=x, recorded=d, ids=ids + 1, source=src)
    with pytest.raises(ValueError):
        driver.read(file)
