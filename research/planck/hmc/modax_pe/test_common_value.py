"""Check the optional rescaled endpoint at and beyond its support."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from .common_value import choose, audit


def test_moving_fallback_is_local_and_does_not_hide_errors():
    def run(ratio, a, b):
        return choose(ratio, 0.06, lambda: a, lambda: b)

    f = jax.jit(run)
    ratio = jnp.array([1.0, 0.88, 1.09, 1.04, jnp.nan, -1.0])
    hi = jnp.broadcast_to(
        jnp.array([1.0, jnp.nan, 2.0, jnp.nan, 1.0, 1.0])[:, None, None], (6, 4, 6)
    )
    native = jnp.ones_like(hi) * 4.0
    q = f(ratio, hi, native)
    assert np.all(q[0] == 1.0) and np.all(q[1:3] == 4.0)
    assert np.all(np.isnan(q[3:]))
    # Dispatching a different row's fallback cannot change this row.
    interior = f(jnp.ones(6), hi, native)
    np.testing.assert_array_equal(q[0], interior[0])
    with pytest.raises(ValueError):
        choose(ratio[:, None], 0.06, lambda: hi, lambda: native)


def test_coverage_includes_rejected_locations():
    info = dict(storage="float64", schedule=dict(margin=0.06, radials=3))
    s = np.array([[[1.0, 1.3]], [[0.8, 1.0]]])
    result = audit(s, info, 2, 2)
    assert result["moving_fallback"] == 2 and result["fallback_per_chain"] == [1, 1]
    with pytest.raises(ValueError):
        audit(s[0], info, 2, 2)
    s[0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        audit(s, info, 2, 2)
