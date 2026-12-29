"""The pipeline must never advance a dependent trajectory or change the order of rows."""

from threading import Event

import jax.numpy as jnp
import numpy as np
import pytest

from .pipeline import prepare_pairs, projection, stream
from .stream import paired_background


def test_overlap_and_drain():
    did_start = Event()

    def prepare(row):
        if row == 1:
            did_start.set()
        return row * 2

    def consume(row, buf):
        if row == 0:
            assert did_start.wait(5)
        return row + buf, {}

    y, ts = stream([0, 1, 2, 3], prepare, consume, overlap=True)
    assert y == [0, 3, 6, 9]
    assert ts["records"][1]["host_begin"] <= ts["records"][0]["gpu_end"]
    assert ts["wall_s"] >= sum(r["interval_s"] for r in ts["records"]) - 1.0e-9
    with pytest.raises(ValueError):
        stream([], prepare, consume, overlap=True)


@pytest.mark.parametrize("width", [2, 4, 8])
@pytest.mark.parametrize("dual", [False, True])
def test_order_across_cpu_buffers_and_projection_groups(dual, width):
    rows = np.arange(48, dtype=np.float64).reshape(8, 6)

    def background(x, d):
        coords = jnp.asarray(x)
        if not d:
            return (coords, coords), None, None
        return (
            (coords, coords),
            (jnp.stack([coords + i for i in range(4)]), jnp.tile(coords, (4, 1, 1))),
            jnp.stack([coords + 3 * i for i in range(6)]),
        )

    def encode(z, dz):
        saved = z[0][None]
        if dz is not None:
            saved = jnp.concatenate((saved, dz[0]))
        return saved, saved

    (prepare, unpack), report = paired_background(background, rows, dual=dual, split=True)
    assert report["buffers"] == 1
    (h, times), values = prepare_pairs(unpack, encode)(prepare(rows))
    assert h.shape == ((5 if dual else 1), 8, 6)
    np.testing.assert_array_equal(h[0], rows)

    def decode(h, t, z, dz):
        return h[0] + t[0], None if dz is None else dz[0]

    def project(cache, z, dz, dp, pt, dpt, ang, small):
        c = pt + z[1]
        return c, None if dz is None else dp + dpt[3][None]

    c, jac = projection(decode, project, width)(h, times, values, ((), (), ()))
    np.testing.assert_array_equal(c, 3 * rows)
    if dual:
        np.testing.assert_array_equal(jac, np.stack([2 * rows + 3 * i + 3 for i in range(6)]))
    else:
        assert jac is None

    def scored(cache, z, dz, dp, pt, dpt, ang, small, y):
        return pt + z[1], y[:, :4], y - jnp.sum(pt, axis=1, keepdims=True)

    aux = jnp.arange(8 * 27).reshape(8, 27)
    out, terms, g = projection(decode, scored, width)(h, times, values, ((), (), ()), aux)
    np.testing.assert_array_equal(out, c)
    np.testing.assert_array_equal(terms, aux[:, :4])
    np.testing.assert_array_equal(g, aux - 2 * rows.sum(-1, keepdims=True))
