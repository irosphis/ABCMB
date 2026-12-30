"""Check the physical mode weights before lowering the joined channel layout."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from . import shared_sky, source_product


@pytest.mark.parametrize("single,join", [(False, True), (True, False), (True, True)])
def test_moving_weights_and_passive_polarization(single, join):
    rng = np.random.default_rng(539)
    k = jnp.geomspace(0.0007, 0.37, 29)
    fine = k[3:-7]
    matrix = jnp.asarray(rng.normal(size=(29, 7)))
    scales = jnp.array([0.998, 1.003, 1.01])
    fields = jnp.asarray(rng.normal(size=(3, 4, 11, 7)))
    dt = (jnp.asarray(rng.normal(size=fields.shape)), jnp.asarray([0.1, 0.3, -0.4]))
    out_dtype = jnp.float32 if single else jnp.float64
    table = jnp.asarray(rng.normal(size=(len(fine), 5, 3, 11)), dtype=out_dtype)
    chi = jnp.linspace(1000.0, 1.0, 11)
    norm = jnp.arange(2.0, 7.0)

    # A nonzero P still contributes E even when its T term is disabled.
    def expected(f, s):
        values = shared_sky.refine(k, matrix, fine, f[None], s, None, 6)
        return shared_sky.transfers(table, values, 0.0, norm, fine, chi)

    def actual(f, s):
        return source_product.transfer(
            table, k, matrix, fine, f, s, 6, 0.0, norm, chi, join=join, single=single
        )

    a = jax.jvp(expected, (fields, scales), dt)
    b = jax.jit(lambda x, y: jax.jvp(actual, (x, y), dt))(fields, scales)
    for lhs, rhs in zip(a, b, strict=True):
        assert lhs.dtype == rhs.dtype == jnp.float64 and lhs.shape == rhs.shape
        for component in range(2):
            ref = np.asarray(lhs[:, :, component])
            error = np.asarray(rhs[:, :, component]) - ref
            assert np.linalg.norm(error) < (5e-6 if single else 5e-13) * np.linalg.norm(ref)


def test_reject_cast_before_geometry():
    dtype = jnp.float64
    x = jnp.ones((2, 4, 10, 7), dtype)
    k = jnp.arange(1.0, 30.0)
    with pytest.raises(ValueError, match="FP64"):
        source_product.channels(
            k,
            jnp.ones((29, 7), dtype),
            k,
            x.astype(jnp.float32),
            jnp.ones(2),
            6,
            join=True,
            single=True,
        )
