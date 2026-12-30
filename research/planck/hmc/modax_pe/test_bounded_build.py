"""CPU executable lifetime across the pilot, preflight and trajectory programs."""

from types import SimpleNamespace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from .bounded_build import retain_pair, retire
from .stream import paired_background


@pytest.mark.parametrize("dual,tau", [(False, False), (True, False), (True, True)])
def test_live_pairs_survive_two_releases_without_retracing(dual, tau):
    traces = []

    @eqx.filter_jit
    def background(rows, diff, *, tau_only=False):
        traces.append((diff, tau_only))
        values = (rows[:, :4] + rows[:, 4:5]) ** 2
        if not diff:
            return values, None
        return values, 2 * (rows[:, 3:4] if tau_only else rows[:, :4])

    x = jnp.arange(24, dtype=jnp.float64).reshape(4, 6) / 4
    expected = background(x[:2], dual, tau_only=tau)
    pinned = retain_pair(background, x, dual, tau_only=tau)
    np.testing.assert_array_equal(pinned(x[:2], dual)[0], expected[0])
    initial = list(traces)
    callback, _ = paired_background(pinned, x, dual=dual, workers=2)
    report = {}
    for i in range(2):
        retire(str(i), report)
        change = x + i + 1
        result, tangent = jax.block_until_ready(jax.jit(callback)(change))
        np.testing.assert_array_equal(result.reshape(4, 4), (change[:, :4] + change[:, 4:5]) ** 2)
        if not dual:
            assert tangent is None
        else:
            rows = change[:, 3:4] if tau else change[:, :4]
            np.testing.assert_array_equal(tangent.reshape(rows.shape), 2 * rows)
    assert initial and initial == traces
    assert [s["stage"] for s in report["build_releases"]] == ["0", "1"]
    with pytest.raises(ValueError):
        pinned(x[:2], not dual)
    with pytest.raises(ValueError):
        pinned(x, dual)


def test_reject_bad_templates_and_inflight_releases():
    with pytest.raises(RuntimeError):
        retire("unsafe", {}, SimpleNamespace(pending=object()))
    with pytest.raises(ValueError):
        retain_pair(None, jnp.ones((1, 6)), True)
    with pytest.raises(ValueError):
        retain_pair(None, jnp.ones((2, 6)), False, tau_only=True)
