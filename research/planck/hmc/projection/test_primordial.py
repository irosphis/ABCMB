"""Validate the linear lensing specialization against a six-seed ABCMB JVP."""

from types import SimpleNamespace
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.interpolate import CubicSpline

from . import lens_map, primordial, spline_blocks


class Background(NamedTuple):
    lna_rec: jax.Array
    tau0: jax.Array

    def tau(self, t):
        return self.tau0 * jnp.exp(0.5 * t)

    def aH(self, t, params):
        return params["h"] * jnp.exp(-0.5 * t) / 3000.0


class Perturbations(NamedTuple):
    k: jax.Array
    lna: jax.Array
    delta_m: jax.Array


def data(row):
    # Synthetic histories exercise both density interpolators, the moving lower
    # endpoint, the observer mask, and the physical log-amplitude convention.
    b, c, h, tau, loga, tilt = row
    bg = Background(-7.0 + b, 9300.0 / h)
    lna = jnp.linspace(-8.0, 0.0, 46)
    k = jnp.geomspace(1e-4, 3.0, 11)
    delta = (1.0 + tau * k) * k**2 / (b + c + k**2)
    pt = Perturbations(k, lna, jnp.exp(lna[:, None]) * delta[None, :])
    p = dict(
        h=h,
        omega_m=b + c,
        omega_r=jnp.array(4.2e-5),
        omega_Lambda=h**2 - b - c - 4.2e-5,
        A_s=1e-10 * jnp.exp(loga),
        n_s=tilt,
    )
    return pt, (bg, p)


@pytest.mark.parametrize("bounded, compact", [(False, False), (True, False), (True, True)])
def test_matter_columns(bounded, compact):
    rows = jnp.asarray(
        [[0.022, 0.12, 0.68, 0.053, 3.04, 0.964], [0.023, 0.11, 0.70, 0.061, 3.12, 0.985]]
    )
    x = jnp.log(data(rows[0])[0].k[:7])
    slopes = CubicSpline(np.asarray(x), np.eye(len(x)), axis=0)(np.asarray(x), 1)
    maps = lens_map.Maps(jnp.eye(len(x)), jnp.asarray(slopes), jnp.empty(0))
    ss = SimpleNamespace(
        ksets=True,
        nonlinear=False,
        k_pivot=0.05,
        n_lna_lensing=57,
        lnk_fine=x,
        n_k_cmb=len(x),
        lensing_ells=jnp.array([2, 11, 75, 217, 440, 826, 2000, 3762]),
    )
    lens = lens_map.LinearLens(ss, maps)
    trial = maps
    if compact:
        edges, weights = spline_blocks.factor(np.asarray(x), np.eye(len(x)), [(4, 4), (7, 7)])
        trial = spline_blocks.Blocks(*jax.device_put((edges, weights)), maps.multipoles)

    def full(t, z):
        return lens.lensing_Cl(ss.lensing_ells, t, *z)

    @jax.jit
    def compare(y):
        seeds = jnp.broadcast_to(jnp.eye(6)[:, None], (6, *y.shape))
        (pt, z), (dpt, dz) = jax.vmap(
            lambda d: jax.jvp(jax.vmap(data), (y,), (d,)), out_axes=(None, 0)
        )(seeds)
        ref = jax.vmap(
            lambda dt, db: jax.jvp(jax.vmap(full), (pt, z), (dt, db)), out_axes=(None, 0)
        )(dpt, dz)
        early = jax.tree.map(lambda a: a[:4], (dpt, dz))
        result = primordial.columns(ss, trial, pt, z, *early, dz[1], bounded=bounded)
        check = jax.vmap(
            lambda t, b, p: lens_map.potential(
                lens_map.LinearLens(ss, trial), ss.lensing_ells, t, b, p, bounded=bounded
            )
        )(pt, *z)
        return ref, result, check

    (pp, dpp), (test, dtest), check = compare(rows)
    np.testing.assert_allclose(check, pp, rtol=1e-12)
    assert np.all(np.isfinite(dtest)) and np.all(pp > 0)
    np.testing.assert_allclose(test, pp, rtol=1e-12)
    np.testing.assert_allclose(dtest / pp, dpp / pp, rtol=5e-12, atol=1e-10)
    np.testing.assert_allclose(dtest[4], test, rtol=1e-13)


def test_mixed_seeds_and_guard_are_row_local():
    pp = jnp.array([[3.0, 4.0], [1.0, 5.0]])
    tilt = jnp.array([[-1.0, 3.0], [2.0, 1.0]])
    p = dict(A_s=jnp.array([2.0, 3.0]), n_s=jnp.ones(2), other=jnp.ones((2, 2)))
    dp = jax.tree.map(lambda a: jnp.zeros((6, *a.shape)), p)
    dp["A_s"] = dp["A_s"].at[4:].set(1.0)
    dp["n_s"] = dp["n_s"].at[4:].set(0.5)
    dp["other"] = dp["other"].at[5, 1, 0].set(0.02)
    out = primordial.restore(pp, tilt, jnp.ones((4, 2, 2)), p, dp)
    np.testing.assert_allclose(out[4:, 0], [[1.0, 3.5], [1.0, 3.5]])
    assert np.isnan(out[:, 1]).all()
    small = primordial.restore(pp, tilt, jnp.ones((1, 2, 2)), p, jax.tree.map(lambda a: a[3:], dp))
    np.testing.assert_allclose(small, out[3:], equal_nan=True)
    with pytest.raises(ValueError):
        primordial.restore(pp, tilt, out, p, dp)
