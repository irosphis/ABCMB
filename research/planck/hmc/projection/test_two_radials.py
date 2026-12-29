"""Check the Bessel identity separately from interpolation errors of the tables."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import spherical_jn

from . import shared_sky, two_radials


@pytest.mark.parametrize("scale", [0.0, 0.71, 1.0])
def test_analytic_moment_and_derivative(scale):
    k = np.geomspace(0.0001, 0.65, 13)
    chi = np.geomspace(13900.0, 5.0, 27)
    x = (k[:, None] * chi[None, :])[:, None, :]
    ell = np.array([2, 4, 9, 14, 17, 22, 67])
    n = ell[None, :, None]
    y = spherical_jn(n, x)
    g = spherical_jn(n, x, derivative=True)
    # Independent expression for phi2 with j_{l+1}.
    high = spherical_jn(n + 1, x)
    quad = ((3 * n * (n - 1) - 2 * x * x) * y + 6 * x * high) / (2 * x * x)
    table = jnp.asarray(np.stack((y, g, quad), axis=2))
    normal = jnp.sqrt(3.0 / 8 * (ell + 2.0) * (ell + 1) * ell * (ell - 1))
    rng = np.random.default_rng(177)
    fields, dots = jnp.asarray(rng.normal(size=(2, 5, 2, 4, len(k), len(chi))))

    def full(a, s):
        return shared_sky.transfers(table, a, s, normal, k, chi)

    def reduced(a, s):
        return two_radials.transfers(table[:, :, :2], a, s, normal, ell, k, chi)

    for f in (full, reduced):
        assert f(fields, scale).shape == (5, 2, 2, len(ell), len(k))
    for a, b in zip(
        jax.jvp(full, (fields, scale), (dots, 0.35)),
        jax.jvp(reduced, (fields, scale), (dots, 0.35)),
        strict=True,
    ):
        np.testing.assert_allclose(a, b, atol=5.0e-13, rtol=5.0e-13)


def test_valid_count():
    with pytest.raises(ValueError):
        shared_sky.Schedule(radials=4)


def test_narrow_product_keeps_the_geometric_derivative():
    """Test both the primal and the dW(s)*U*ds term on an uneven grid."""
    rng = np.random.default_rng(1823)
    k = jnp.geomspace(0.00015, 0.5, 43)
    nodes = k[3:39]
    ref = jnp.linspace(13910.0, 18.0, 17)
    m = jnp.asarray(rng.normal(size=(len(k), 9)))
    table = jnp.asarray(rng.normal(size=(len(nodes), 11, 2, len(ref))), dtype=jnp.float32)
    inp = jnp.asarray(rng.normal(size=(5, 2, 4, len(ref), 9)))
    inp = inp.at[1].set(0.0)
    s = jnp.asarray([1.0, 0.9987])
    ds = jnp.asarray(rng.normal(size=(4, 2)))
    ell = jnp.arange(2.0, 13.0)
    norm = jnp.sqrt(3.0 / 8 * (ell + 2) * (ell + 1) * ell * (ell - 1))

    def compute(x, s, ds, mode):
        buf = shared_sky.refine(k, m, nodes, x, s, ds, 6, product_dtype=mode)
        assert buf.dtype == (mode or x.dtype)
        return two_radials.transfers(
            table, buf, 0.97, norm, ell, nodes, ref, out_dtype=jnp.float64 if mode else None
        )

    narrow = compute(inp, s, ds, jnp.float32)
    wide = compute(inp, s, ds, None)
    assert narrow.dtype == wide.dtype == jnp.float64
    for i in range(5):
        for j in range(2):
            for f in range(2):
                base = wide[i, j, f]
                assert np.linalg.norm(base) > 0
                assert np.linalg.norm(narrow[i, j, f] - base) < 2.0e-6 * np.linalg.norm(base)

    def primal(x, s):
        return compute(x[None], s, None, jnp.float32)[0]

    value, derivatives = jax.vmap(
        lambda dx, d: jax.jvp(primal, (inp[0], s), (dx, d)), out_axes=(None, 0)
    )(inp[1:], ds)
    np.testing.assert_allclose(narrow[0], value, rtol=2.0e-6, atol=1.0e-6)
    error = np.linalg.norm(narrow[1:] - derivatives, axis=(-2, -1))
    assert np.max(error / np.linalg.norm(derivatives, axis=(-2, -1))) < 3.0e-6


def test_select_wave_precision_only_for_packed_radials():
    assert shared_sky.Schedule().wave_precision == "float64"
    shared_sky.Schedule(radials=2, wave_precision="float32")
    with pytest.raises(ValueError):
        shared_sky.Schedule(wave_precision="float32")
    with pytest.raises(ValueError):
        shared_sky.Schedule(radials=2, wave_precision="float16")
