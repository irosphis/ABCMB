"""Independent CPU tests of the wide radial contraction and narrow lens groups."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from . import common_grid, long_waves, shared_sky, moving_angles, radial
from .test_moving_angles import sample


@pytest.mark.parametrize("radials", [2, 3])
def test_nodes_on_mixed_origins(radials):
    # The native prefix crosses a tile boundary. Changes of k, the blue window
    # and the physical quadrature must enter even though the tables are fixed.
    rng = np.random.default_rng(5015)
    k = jnp.geomspace(0.001, 0.34, 24)
    nb = 16
    ss = SimpleNamespace(
        k_axis_transfer=k,
        k_node_matrix=jnp.asarray(rng.normal(size=(24, 7))),
        scale_pol=0.93,
        k_pivot=0.05,
        lensing_ells_indices=jnp.arange(7),
    )
    settings = shared_sky.Schedule(tile=8, radials=radials, bounded=True, reduce_waves=True)
    blocks = ((0, 8, 0, 4, 4), (8, 16, 0, 7, 6), (16, 24, 2, 7, 7))
    tables = tuple(jnp.asarray(rng.normal(size=(8, n, radials, 17))) for *_, n in blocks)
    cache = shared_sky.Reference(jnp.linspace(510.0, 10.0, 17), jnp.ones(17), tables)
    fields = jnp.asarray(rng.normal(size=(nb, 4, 17, 7)))
    small = jnp.asarray(rng.normal(size=(1, nb, 2, 5, 11)))
    scales = jnp.linspace(0.977, 1.035, nb)
    p = dict(A_s=jnp.linspace(1.8e-9, 2.3e-9, nb), n_s=jnp.linspace(0.92, 1.03, nb))

    def actual(q, r, low, params):
        return common_grid.reduce_nodes(ss, cache, blocks, settings, q, r, low, params)

    full = shared_sky.apply(ss, cache, blocks, settings, fields[None], scales, None)
    expected = jax.vmap(lambda t, x, r, y: long_waves.nodes(ss, t, x, r, y))(
        full[0], small[0], scales, p
    )
    result = jax.jit(actual)(fields, scales, small, p)
    np.testing.assert_allclose(result, expected, rtol=2e-11, atol=2e-11)
    assert np.isfinite(result).all()
    with pytest.raises(ValueError, match="FP64"):
        actual(fields.astype(jnp.float32), scales, small, p)
    with pytest.raises(ValueError, match="native"):
        actual(fields, scales, small[0], p)


def test_lens_takes_raw_nodes_in_independent_batches():
    ss, geometry, initial, _ = sample()
    x = tuple(jax.tree.map(lambda a: jnp.concatenate([a] * 4), initial))
    original = moving_angles.build(ss, "factored", False)
    from_nodes = moving_angles.build(ss, "factored", False, nodes=True)
    expected = jax.jit(original)(geometry, x, None)[0]
    raw = jax.vmap(lambda tr, p: radial.node_spectra(ss, tr, p))(x[0], x[-1])

    def lens(q):
        return from_nodes(geometry, q, None)[0]

    def chunk(width):
        return jax.jit(lambda v: common_grid.chunks(lens, width, v))((raw, *x[1:]))

    for width in [1, 2, 8]:
        np.testing.assert_allclose(chunk(width), expected, atol=2e-8, rtol=1e-10)
    for width in (0, 3, 9):
        with pytest.raises(ValueError):
            chunk(width)
    with pytest.raises(ValueError, match="three"):
        lens((raw[:, :2], *x[1:]))
