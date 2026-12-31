import jax
import jax.numpy as jnp
import numpy as np
import pytest

from . import shared_sky, time_panels as tp
from .source_product import PRODUCTS

jax.config.update("jax_enable_x64", True)


def test_subset():
    q = np.asarray(tp.project(jnp.eye(499), tp.plan()))
    assert q.shape == (499, 224)
    np.testing.assert_allclose(q.T @ q, np.eye(224), rtol=0, atol=2e-15)
    keep = tp.plan().keep
    np.testing.assert_array_equal(q[:, :144], np.eye(499)[:, keep])
    for i in range(8):
        test = np.linspace(-1, 1, 499) ** i
        np.testing.assert_allclose(q @ (q.T @ test), test, rtol=0, atol=32 * np.finfo(float).eps)
    with pytest.raises(ValueError):
        tp.project(jnp.zeros((4, 500)), tp.plan())


def test_radial_actions():
    rng = np.random.default_rng(4)
    panels = tp.plan()
    q = np.asarray(tp.project(jnp.eye(499), panels))
    k = jnp.linspace(0.06, 0.20, 20)
    waves = k[7:11]
    chi = jnp.geomspace(13932.0, 67.0, 499)
    scales = jnp.asarray([0.996, 1.031])
    matrix = jnp.asarray(rng.normal(size=(20, 10)))
    fields = jnp.asarray(rng.normal(size=(2, 4, 499, 10)))
    table = jnp.asarray(rng.normal(size=(4, 7, 3, 499)), dtype=jnp.float32)
    norm = jnp.arange(7, dtype=jnp.float64) + 3
    m = tp.project(fields.swapaxes(-1, -2), panels).swapaxes(-1, -2)
    projected = tp.radial(table, chi, panels)
    # Explicitly reconstruct the three temperature fields and P in the time domain.
    rec = jnp.einsum("td,bfdj->bftj", q, m)
    baseline = PRODUCTS["separate32"](table, k, matrix, waves, rec, scales, 6, 0.77, norm, chi)
    test = tp.transfer(projected, k, matrix, waves, m, scales, 6, 0.77, norm)
    assert test.shape == baseline.shape == (1, 2, 2, 7, 4)
    for x, y in zip(test[0].swapaxes(0, 1), baseline[0].swapaxes(0, 1), strict=True):
        assert np.linalg.norm(x - y) / np.linalg.norm(y) < 3e-6
    np.testing.assert_allclose(
        projected[1], (np.asarray(table[:, :, 0]) / np.asarray(chi) ** 2) @ q, rtol=2e-6, atol=5e-14
    )


def test_mode_support():
    blocks = [(192 * i, 192 * (i + 1), 122 if i >= 2 else 0, 184, 130) for i in range(13)]
    tp.validate(blocks)
    with pytest.raises(ValueError):
        tp.validate([*blocks[:-1], (2304, 2496, 121, 184, 130)])
    with pytest.raises(ValueError):
        tp.validate(blocks[:-1])
    with pytest.raises(ValueError):
        tp.operator(type("SS", (), {})(), blocks, shared_sky.Schedule())


def test_linear_transpose_and_moving_source():
    panels = tp.plan()
    x = jnp.cos(jnp.arange(499) / 70.0)
    y = jnp.sin(jnp.arange(tp.CHANNELS) / 35.0)

    def op(v):
        return tp.project(v, panels)

    # This linear operator is fixed across all cosmologies.
    (value, dot) = jax.jvp(op, (x,), (x**2,))
    (back,) = jax.linear_transpose(op, x)(y)
    np.testing.assert_allclose(dot, op(x**2), rtol=0, atol=2e-15)
    np.testing.assert_allclose(value @ y, x @ back, rtol=1e-13, atol=1e-13)


def test_integer_basis_matches_discrete_legendre_space():
    import hashlib

    digest = hashlib.sha256()
    for item in tp.plan():
        digest.update(item.tobytes())
    assert digest.hexdigest() == "c1a03744d64b6883d9e3ba014a4797a9dcae8f500bbcb90c01bfe7406a0aa260"
    for length in (34, 35, 38, 39):
        z = np.linspace(-1, 1, length)
        q = np.linalg.qr(np.polynomial.legendre.legvander(z, 7), mode="reduced")[0]
        p = tp.gram(length)
        np.testing.assert_allclose(p.T @ p, np.eye(8), rtol=0, atol=2e-15)
        np.testing.assert_allclose(p @ p.T, q @ q.T, rtol=0, atol=2e-15)
    with pytest.raises(ValueError):
        tp.gram(7)
