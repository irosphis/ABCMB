"""Check distance scaling, interpolation and derivatives of the research projection."""

import jax
import jax.numpy as jnp
import numpy as np

from research.planck.hmc.projection.operator_table import transform


def test_moving_sources_and_stencil_derivative():
    k = jnp.linspace(0.02, 0.3, 19)
    ref = jnp.linspace(12., 0.5, 13)
    measure = jnp.linspace(0.8, 1.1, len(ref))
    amps = jnp.arange(1., 5.)[:, None, None]

    def evaluate(s):
        # The second axis of the unprojected sources runs from early to late.
        chi = s * ref + 0.01 * (s - 1) * (ref - ref[0])**2
        channels = amps * (chi[:, None]**2 + k[None, :]**3)
        return transform(channels, chi, k, ref, measure)

    def analytic(s):
        return amps * ((s * ref)**2 + (k[:, None] / s)**3) * s * measure, k / s

    for s in [1., 0.9987, 1.0013]:
        expected = jax.jvp(analytic, (s,), (1.,))
        actual = jax.jvp(evaluate, (s,), (1.,))
        for obs, exp in zip(jax.tree.leaves(actual), jax.tree.leaves(expected)):
            np.testing.assert_allclose(obs, exp, rtol=2e-11, atol=2e-11)
        np.testing.assert_allclose(actual[0][1][:, None] * s * ref, k[:, None] * ref)
        step = 2.e-6
        diff = (evaluate(s + step)[0] - evaluate(s - step)[0]) / (2 * step)
        np.testing.assert_allclose(actual[1][0], diff, rtol=5e-8, atol=5e-8)


def test_transpose_preserves_physical_quadrature_and_jvp():
    from research.planck.hmc.projection.operator_table import deposit

    ref = jnp.linspace(11., 0.1, 22)
    base = jnp.cos(ref)[None, :] * jnp.arange(1., 4.)[:, None]

    def radial(x):
        return (1. - 0.02 * x**2 + 0.01 * x**4) / 12.

    def integral(x):
        chi = ref * (1 + 0.02 * x * jnp.sin(ref))
        w = 1. + 0.0005 * x * ref
        f = base * (1 + x * ref)
        ref_value = jnp.sum(f * w * radial(chi), axis=-1)
        on_table = jnp.sum(deposit(f, chi, w, ref) * radial(ref), axis=-1)
        return ref_value, on_table

    for x in [0., 0.08]:
        for native, cached in jax.jvp(integral, (x,), (1.,)):
            np.testing.assert_allclose(native, cached, rtol=3e-12, atol=2e-12)


def test_taper_preserves_wave_order_and_aligned_spectra():
    k = jnp.geomspace(0.001, 0.15, 40)
    ref = jnp.linspace(12., 0.5, 13)
    measure = jnp.linspace(0.8, 1.1, len(ref))
    fields = jnp.cos(k[None, None, :] * ref[None, :, None])
    fields = jnp.tile(fields, (4, 1, 1))

    def run(s):
        return transform(fields, s * ref, k, ref, measure, s * measure, low=20, taper=True)

    aligned, modes = run(1.)
    np.testing.assert_allclose(aligned, fields.swapaxes(1, 2) * measure, rtol=1e-12)
    np.testing.assert_allclose(modes, k)
    for s in (0.9987, 1.0013):
        (data, modes), (derivative, _) = jax.jvp(run, (s,), (1.,))
        assert bool((jnp.diff(modes) > 0.).all())
        np.testing.assert_array_equal(modes[:8], k[:8])
        np.testing.assert_allclose(modes[20:], k[20:] / s)
        assert np.all(np.isfinite(data)) and np.all(np.isfinite(derivative))
        h = 1.e-6
        fd = (run(s + h)[0] - run(s - h)[0]) / (2 * h)
        np.testing.assert_allclose(derivative, fd, rtol=1e-7, atol=1e-7)


def test_radial_cache_partitions_preserve_layout():
    import pytest
    from research.planck.hmc.projection.lensed import build_cache, table_bytes

    waves = jnp.geomspace(0.001, 0.25, 36).reshape(6, 6)
    indices = jnp.asarray([0, 1, 4, 12])
    ref = jnp.linspace(400., 15., 12)
    for dtype in (jnp.float32, jnp.float64):
        single = build_cache(indices, waves, ref, dtype, 1)
        parts = build_cache(indices, waves, ref, dtype, 3)
        assert len(parts) == 3
        np.testing.assert_array_equal(jnp.concatenate(parts), single[0])
        assert table_bytes((ref, ref, parts)) == single[0].nbytes
    with pytest.raises(ValueError):
        build_cache(indices, waves, ref, jnp.float64, 4)
