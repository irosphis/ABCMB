"""Compare a direct nonuniform trapezoid and its JVP against in-tile accumulation."""

from types import SimpleNamespace as NS

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from . import long_waves, shared_sky, wave_sum
from .radial import node_spectra


@pytest.mark.parametrize("width", [0, 7, 11])
@pytest.mark.parametrize("n", [1, 2, 5, 20])
def test_join(width, n):
    rng = np.random.default_rng(906)
    k = jnp.asarray(np.geomspace(0.001, 0.4, 20))
    ss = NS(k_axis_transfer=k, k_pivot=0.05)
    y = jnp.asarray(rng.normal(size=(5, 3, 2, 8, len(k))))
    small = jnp.asarray(rng.normal(size=(5, 3, 2, 4, width)))
    s = jnp.array([0.96, 1.0, 1.049])
    ds = jnp.asarray(rng.normal(size=(4, 3)))
    p = dict(A_s=jnp.array([1.93, 2.06, 2.4]), n_s=jnp.array([0.95, 1.03, 0.99]))
    dp = jax.tree.map(lambda a: jnp.asarray(rng.normal(size=(6, *a.shape))), p)

    def reference(t, tail, scale, p):
        if width:
            return long_waves.nodes(ss, t, tail, scale, p)
        return node_spectra(ss, t, {**p, "A_s": p["A_s"] * scale ** (1 - p["n_s"])})

    def pad(a):
        return jnp.pad(a, [(0, 2)] + [(0, 0)] * (a.ndim - 1))

    base = (y[0], small[0], s, p)
    tangent = (pad(y[1:]), pad(small[1:]), pad(ds), dp)
    value, dots = jax.vmap(lambda *v: jax.jvp(jax.vmap(reference), base, v), out_axes=(None, 0))(
        *tangent
    )
    expected = jnp.concatenate((value[None], dots))

    def tiled(tr, lo, s, ds, p, dp):
        counts = len(k) // n
        w = wave_sum.weights(ss, s, ds, p, dp, width)
        get = lambda i: jax.lax.dynamic_slice_in_dim(tr, i * counts, counts, axis=-1)
        ans = wave_sum.reduce_tiles(get, w, n)
        if width:
            w_small = wave_sum.weights(ss, s, ds, p, dp, width, tail=True)
            ans = wave_sum.add_native(ans, lo, w_small)
        return ans

    for args, ref in [
        ((y[:1], small[:1], s, None, p, None), expected[:1]),
        (
            (
                y[jnp.array([0, 4])],
                small[jnp.array([0, 4])],
                s,
                ds[3:],
                p,
                jax.tree.map(lambda a: a[3:], dp),
            ),
            expected[jnp.array([0, 4, 5, 6])],
        ),
        ((y, small, s, ds, p, dp), expected),
    ]:
        actual = jax.jit(tiled)(*args)
        np.testing.assert_allclose(actual, ref, atol=8.0e-12, rtol=1.0e-13)


def test_seam():
    k = jnp.array([0.001, 0.003, 0.1, 0.13, 0.19, 0.21])
    w = wave_sum.widths(k)
    # A sum of independent trapezoids would lose all the weight near these joins.
    for i in [1, 2, 3, 4]:
        x = jnp.zeros_like(k).at[i].set(1.0)
        np.testing.assert_allclose(jnp.dot(w, x), jnp.trapezoid(x, k), rtol=1.0e-15)


def test_reject_shape_errors():
    with pytest.raises(ValueError):
        shared_sky.Schedule(reduce_waves=True)
    with pytest.raises(ValueError):
        wave_sum.widths(jnp.array([1.0]))
    with pytest.raises(ValueError):
        wave_sum.reduce_tiles(None, jnp.ones((7, 1, 20)), 3)
    with pytest.raises(ValueError):
        wave_sum.integrate(jnp.zeros((5, 2, 2, 10, 8)), jnp.zeros((5, 2, 8)))
    with pytest.raises(ValueError):
        wave_sum.integrate(jnp.zeros((1, 2, 2, 10, 7)), jnp.zeros((1, 2, 8)))
