"""Shape and JVP contracts for the five arrays used by the physical projection."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from . import source_tiles as src, tiles


def test_all_matter_knots_and_only_physical_optical_times():
    modes = jnp.arange(7.0)
    times = jnp.arange(11.0)
    data = jnp.arange(4 * 10 * 7.0).reshape(4, 10, 7)
    density = times[:, None] * 3 + modes
    record = src.join(data, density)
    assert record.shape == (7, 11, 5)
    np.testing.assert_array_equal(record[:, -1, :4], 0)
    table = src.unpack(record, times, modes)
    np.testing.assert_array_equal(table.delta_m, density)
    np.testing.assert_array_equal(table.optical_sources, data)
    with pytest.raises(ValueError):
        src.join(data, density[:-1])
    with pytest.raises(ValueError):
        src.unpack(record, times, modes[1:])


def test_tile_scatter_passes_only_physical_channels_and_rows():
    k = np.linspace(0.1, 1.0, 11)
    modes = len(k)
    n = 2
    start = jnp.arange(5 * n * modes, dtype=float).reshape(5, n, modes)
    saves = jnp.linspace(0.0, 1.0, 6)
    offset = jnp.arange(5.0)

    def scales(w, b):
        level = np.where(w < 0.5, 1.0, 2.0)
        return level, np.repeat(level[:, None], b, axis=0)

    def read(tab, lo, hi, ic, t, *, tile_k):
        block = lo[..., None, None] + t[:, None] * jnp.arange(25.0)
        counters = jnp.ones((*lo.shape[1:], 4), jnp.int32)
        work = jnp.ones((*lo.shape[1:], 4, 3), jnp.int32)
        return block, counters, work

    def emit(h, t, w, bias):
        return h[..., ::5] + w[:, None, None] * bias

    schedule = tiles.schedule(k, 3, scales)
    fn = tiles.tiled(read, k, n, 5, True, schedule, emit=emit)
    args = (None, start, start, start[..., None], saves)
    output, status, work = jax.jit(fn)(*args, offset)
    ref = emit(read(*args, tile_k=k)[0], saves, jnp.asarray(k), offset)
    assert output.shape == (5, n, modes, len(saves), 5)
    np.testing.assert_allclose(output, ref, rtol=1e-6)
    np.testing.assert_array_equal(status, 1)
    np.testing.assert_array_equal(work, 1)


def test_emitter_keeps_full_moving_time_and_background_derivatives(monkeypatch):
    from projection import channels

    nt, nk = 6, 4
    k = jnp.arange(1.0, nk + 1.0)
    t = jnp.arange(nt, dtype=float)
    a = jnp.arange(nk * nt, dtype=float).reshape(nk, nt, 1)

    class Reader:
        def make_output_table(self, lna, state, args, *, k):
            b, p = args
            d = state[0] * b + lna[:, None] * k * p
            return SimpleNamespace(delta_m=d)

    def channels_from_table(ss, pt, bg, p, *, all_modes):
        assert all_modes
        return jnp.stack([pt.delta_m[:-1] * bg] * 4), None, None

    monkeypatch.setattr(channels, "coarse", channels_from_table)
    emit = src.emitter(
        SimpleNamespace(_table_layout=lambda: ((1,), Reader())), SimpleNamespace(nonlinear=False)
    )

    def columns(x, dx):
        return jnp.stack((x, jnp.broadcast_to(dx, x.shape)))[:, None]

    h = columns(a, 1.0)
    times = columns(t, 7.0)
    z = (jnp.array([2.0]), jnp.array([3.0]))
    dz = (jnp.array([[5.0]]), jnp.array([[11.0]]))
    result = jax.jit(emit)(h, times, k, z, dz)
    decoder = src.decoder(k)
    pt, dp = decoder(result, times, z, dz)
    density = a[..., 0].T * 2 + t[:, None] * k * 3
    dot = 2.0 + a[..., 0].T * 5 + (7.0 * 3 + t[:, None] * 11) * k
    np.testing.assert_allclose(pt.delta_m[0], density)
    np.testing.assert_allclose(dp.delta_m[0, 0], dot)
    np.testing.assert_allclose(dp.optical_sources[0, 0, 0], (dot * 2 + density * 5)[:-1])
    np.testing.assert_allclose(dp.lna[0, 0], 7.0)
    np.testing.assert_array_equal(dp.k, 0.0)
    value = emit(h[:1], times[:1], k, z, None)
    np.testing.assert_array_equal(result[:1], value)
    with pytest.raises(ValueError):
        decoder(result, times, z, None)
