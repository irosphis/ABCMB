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


def test_alternate_table_record_and_native_fallback():
    from projection.shared_sky import Reference
    from projection.common_grid import storage_info
    from .common_endpoints import cheaper_storage

    t = jnp.linspace(-2.4, 0.7, 24, dtype=jnp.float64).reshape(1, 1, 3, 8)
    grid = Reference(jnp.arange(8.0), jnp.ones(8), (t, -t))
    master = storage_info(grid, False)
    assert master["master_table_bytes"] == master["table_bytes"] == 2 * t.nbytes
    alt, _, _ = cheaper_storage((grid, None, None))
    info = dict(storage_info(alt, True), schedule=dict(margin=0.06, radials=3))
    assert info["largest_master_tile_bytes"] == t.nbytes
    assert info["master_table_bytes"] == master["master_table_bytes"]
    assert alt.chi is grid.chi and alt.measure is grid.measure
    assert info["storage"] == "float32" and info["table_bytes"] == t.nbytes
    np.testing.assert_array_equal(alt.tables[0], np.asarray(t).astype(np.float32))
    result = audit(np.array([[[0.9, 1.0]]]), info, 1, 2)
    assert result["table_dtype"] == "float32" and result["fallback_per_chain"] == [1, 0]
    with pytest.raises(ValueError):
        storage_info(alt, False)
    info["table_bytes"] += 1
    with pytest.raises(ValueError, match="size"):
        audit(np.array([[[1.0]]]), info, 1, 1)


def test_contour_labels_distinguish_discretizations():
    from reference.contours import CAPTION
    from .stream_analysis import sky_source

    names = [sky_source(False, None), sky_source(True, None)]
    for storage in ("float64", "float32"):
        names.append(sky_source(True, {"storage": storage}))
    assert len({CAPTION[k] for k in names}) == 4
    assert "FP64" in CAPTION[names[2]] and "FP32 tables" in CAPTION[names[3]]
    for split, dtype in [(False, "float64"), (True, "float16")]:
        with pytest.raises(ValueError):
            sky_source(split, {"storage": dtype})
