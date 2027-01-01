"""Forward banded transfers versus a full JVP, including both primordial directions."""

from types import SimpleNamespace as NS

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from . import compact_lens, compact_response, packed_bands, source_product, time_panels, wave_sum


@pytest.mark.parametrize("projected", [False, True])
@pytest.mark.parametrize("scale_pol", [0.0, 1.0])
def test_packed_radial_directions(projected, scale_pol):
    rng = np.random.default_rng(527)

    def sample(*shape, dtype=jnp.float64):
        return jnp.asarray(rng.normal(size=shape), dtype)

    with jax.enable_x64():
        k = jnp.geomspace(0.0007, 0.37, 29)
        wave = k[3:-7]
        scales = jnp.array([0.998, 1.003, 1.010])
        fields = sample(5, 3, 4, 11, 7)
        ds = sample(4, 3) * 0.01
        node_matrix = sample(29, 7)
        norm = jnp.arange(2.0, 7.0)
        t = sample(len(wave), 5, 3, 11, dtype=jnp.float32)
        e = sample(len(wave), 5, 11, dtype=jnp.float32)
        table = (t, e) if projected else t
        chi = None if projected else jnp.linspace(13800.0, 11.0, 11)

        def reference(f, s):
            args = (table, k, node_matrix, wave, f, s, 6, scale_pol, norm)
            if projected:
                return time_panels.transfer(*args)[0]
            return source_product.PRODUCTS["separate32"](*args, chi)[0]

        def direction(dfield, dscale):
            return jax.jvp(reference, (fields[0], scales), (dfield, dscale))

        base, derivatives = jax.vmap(direction, out_axes=(None, 0))(fields[1:], ds)
        expected = jnp.concatenate((base[None], derivatives))
        actual = jax.jit(
            lambda f, s, d: packed_bands.transfer(
                table, k, node_matrix, wave, f, s, d, 6, scale_pol, norm, chi
            )
        )(fields, scales, ds)
        assert actual.dtype == jnp.float64 and actual.shape == expected.shape
        for i in range(5):
            for j in range(2):
                ref = np.asarray(expected[i, :, j])
                err = np.asarray(actual[i, :, j]) - ref
                assert np.linalg.norm(err) < 1e-5 * np.linalg.norm(ref)


def test_all_primary_and_lensing_derivatives():
    rng = np.random.default_rng(613)

    def sample(*shape):
        return jnp.asarray(rng.normal(size=shape), jnp.float64)

    with jax.enable_x64():
        grid = jnp.geomspace(0.003, 0.35, 23)
        ss = NS(k_axis_transfer=grid, k_pivot=0.05, ells=jnp.arange(2, 24))
        optics = compact_lens.build(top=36, count=9, dtype=jnp.float64)
        maps = NS(multipoles=jnp.eye(35))
        contexts = optics, maps
        f = sample(3, 2, 35, len(grid)) * 0.01
        scale = jnp.array([0.998, 1.003, 1.016])
        phi = sample(3, len(optics.nodes)) * 1e-14
        amp = jnp.array([2.10, 2.11, 2.12]) * 1e-9
        tilt = jnp.array([0.96, 0.962, 0.966])
        args = f, scale, phi, amp, tilt
        df = sample(4, *f.shape) * 0.01
        ds = sample(4, 3) * 0.005
        # Include nonzero lensing directions for both primordial coordinates.
        dpp = sample(6, *phi.shape) * 1e-14
        da = jnp.zeros((6, 3)).at[4].set(amp)
        dn = jnp.zeros((6, 3)).at[5].set(1.0)
        dots = df, ds, dpp, da, dn

        def high(cache, fields, s, w, ds=None):
            del cache
            factor = s[:, None, None, None]
            if ds is None:
                tr = (fields * factor)[None]
            else:
                tr = fields * factor
                tr = tr.at[1:].add(fields[0] * ds[:, :, None, None, None])
            return wave_sum.integrate(tr, w)

        sky = compact_response.transfer(ss, high, None, contexts)
        ref, dref = compact_response.columns(sky, args, dots)
        value, deriv = packed_bands.columns(ss, high, None, contexts, args, dots)
        np.testing.assert_allclose(value, ref, rtol=1e-11, atol=1e-13)
        np.testing.assert_allclose(deriv, dref, rtol=1e-10, atol=1e-12)
        assert np.linalg.norm(deriv[4]) > 0 and np.linalg.norm(deriv[5]) > 0
        with pytest.raises(ValueError, match="potential"):
            packed_bands.columns(ss, high, None, contexts, args, (df, ds, dpp[:4], da, dn))
