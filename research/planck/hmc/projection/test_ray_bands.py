import jax
import jax.numpy as jnp
import numpy as np
import pytest

from . import ray_bands as rays, time_panels

jax.config.update("jax_enable_x64", True)


def test_physical_band():
    t = np.linspace(-7.29, 0.0, 500)
    meta = rays.epochs(t, 13870.0)
    stop = meta["late_index"]
    assert t[stop - 1] <= -np.log(41.0) < t[stop]
    k = np.array([0.001, 0.02, np.sqrt(2.0) * 0.02, 0.04, 0.1, 0.4])
    s = rays.taper(k, stop)
    np.testing.assert_array_equal(s[:, :stop], 1.0)
    np.testing.assert_allclose(s[:, stop], [1.0, 1.0, 0.5, 0.0, 0.0, 0.0], atol=2e-15)
    ell = np.array([2, 18, 150, 1180, 2508, 3762])
    mask = rays.support(k, ell, 13925.0, 13870.0)
    for i, w in enumerate(k):
        for j, l in enumerate(ell):
            assert bool(mask[i, j]) == bool(
                w >= max(0, l - 4 * l ** (1 / 3)) / 13925 and w <= (l + 2500) / 13870
            )
    blocks = ((0, 3, 0, 3, 6), (3, 5, 0, 3, 5), (5, 6, 0, 3, 3))
    assert rays.bounds(mask, blocks) == ((0, 3), (0, 4), (0, 0))
    with pytest.raises(ValueError):
        rays.epochs(t[:-1], 13872.0)
    with pytest.raises(ValueError):
        rays.support(k, ell, 13213.0, 13872.0)


def test_projected_support():
    stop = 245
    panels = rays.plan(stop)
    q = np.asarray(time_panels.project(jnp.eye(499), panels))
    assert q.shape == (499, 120)
    np.testing.assert_array_equal(q[stop:], 0.0)
    np.testing.assert_allclose(q.T @ q, np.eye(120), rtol=0, atol=2e-15)
    for n in range(8):
        v = np.linspace(-1, 1, 499) ** n
        np.testing.assert_allclose((q @ (q.T @ v))[:stop], v[:stop], atol=5e-15)
    with pytest.raises(ValueError):
        rays.plan(110)


def test_high_mode_polarization():
    rng = np.random.default_rng(191)
    n, stop = 2, 245
    panels = rays.plan(stop)
    raw = jnp.asarray(rng.normal(size=(n, 4, 3, 499)), jnp.float64)
    chi = jnp.linspace(13870.0, 12.0, 499)
    t = time_panels.project(raw, panels)
    e = time_panels.project(raw[:, :, 0] / chi**2, panels)
    source = jnp.asarray(rng.normal(size=(n, 3, 499)))
    projected = time_panels.project(source, panels)
    # Apply the same orthogonal projector to the source only in this reference.
    q = np.asarray(time_panels.project(jnp.eye(499), panels))
    restored = source @ q @ q.T
    np.testing.assert_allclose(
        jnp.einsum("wlct,wct->wl", t, projected),
        jnp.einsum("wlct,wct->wl", raw, restored),
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        jnp.einsum("wlt,wt->wl", e, projected[:, 2]),
        jnp.einsum("wlt,wt->wl", raw[:, :, 0], restored[:, 2] / chi**2),
        rtol=1e-12,
        atol=2e-18,
    )
