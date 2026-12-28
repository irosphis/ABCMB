"""Test the wave layout and the final scatter without an ODE kernel."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from .tiles import schedule, tiled


def weights(waves, batch):
    tier = np.digitize(waves, [0.01, 0.50232097996148495], right=True)
    return np.array([1000.0, 1, 1])[tier], np.repeat(np.array([10.0, 1, 0.1])[tier, None], batch, 0)


def grid():
    return np.concatenate(
        (np.linspace(1.0e-5, 0.01, 69), np.linspace(0.011, 0.50, 120), np.linspace(0.51, 4.34, 11))
    )


@pytest.mark.parametrize("tiles, width", [(1, 200), (2, 101), (4, 51), (5, 41), (11, 19)])
def test_every_tile_preserves_static_tolerances(tiles, width):
    waves = grid()
    ids, dst = schedule(waves, tiles, weights)
    assert ids.shape == dst.shape == (tiles, width)
    for row in ids:
        for a, b in zip(weights(waves[ids[0, ::-1]], 7), weights(waves[row[::-1]], 7), strict=True):
            np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(np.sort(dst.ravel()), np.arange(dst.size))
    mask = dst < len(waves)
    np.testing.assert_array_equal(ids[mask], dst[mask])


@pytest.mark.parametrize("aligned,cols", [(True, 5), (False, 1)])
def test_tiled_all_modes_all_columns(aligned, cols):
    k = grid()
    batch = 2
    shape = (cols, batch, len(k))
    begin = jnp.arange(np.prod(shape), dtype=jnp.float64).reshape(shape)
    end = begin - 0.5
    initial = begin[..., None] * 2
    times = jnp.array([0.0, 1.0, 2.0, 3.0, 4.0])
    phases = 4 if aligned else 1

    def read(table, start, cut, x, saves, *, tile_k):
        v = start + cut + x[..., 0] + table + tile_k
        history = (v[..., None] + saves)[..., None]
        counters = jnp.broadcast_to(start[0, :, :, None].astype(jnp.int32), (*start.shape[1:], 4))
        work = jnp.broadcast_to(counters[..., None, :3], (*start.shape[1:], phases, 3))
        return history, counters, work

    inputs = (jnp.array(4.0), begin, end, initial, times)
    kernel = tiled(read, k, batch, 1, aligned, schedule(k, 4, weights))
    golden = read(*inputs, tile_k=jnp.asarray(k))
    got = jax.jit(kernel)(*inputs)
    for a, b in zip(golden, got, strict=True):
        np.testing.assert_allclose(a, b, atol=5.0e-12, rtol=1.0e-13)


def test_no_empty_physical_axis():
    for tiles in (0, -1, 201):
        with pytest.raises(ValueError):
            schedule(grid(), tiles, weights)
