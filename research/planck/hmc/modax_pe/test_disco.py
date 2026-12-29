"""Column, slicing and timing tests that need neither the external solver nor Planck data."""

import sys
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from .compare_disco import costs
from .disco_planck import optics, physical


def test_inverse_optical_depth_chain_rule():
    r = np.random.default_rng(46)
    x = r.normal(size=(8, 27))
    z = r.uniform(6, 9, size=8)
    dz = r.normal(size=(8, 4))
    dz[:, 3] += 120
    point, d = physical(x, z, dz)
    np.testing.assert_array_equal(point[:, 3], z)
    np.testing.assert_array_equal(d[:4, :, 3], dz.T)
    v = r.normal(size=6)
    expect = np.tile(v, (8, 1))
    expect[:, 3] = dz @ v[:4]
    np.testing.assert_allclose(np.einsum("j,jni->ni", v, d), expect)
    with pytest.raises(ValueError):
        physical(x, z, -dz)


def test_pair_projection_and_primordial_directions(monkeypatch):
    def project(unused, x, s):
        return s * x[:, 0, None, None] + x[:, 4, None, None] * x[:, 5, None, None]

    monkeypatch.setitem(sys.modules, "disco_reference", SimpleNamespace(project=project))
    random = np.random.default_rng(18)
    x, dirs = physical(random.normal(size=(8, 27)), np.arange(3, 11), np.ones((8, 4)))
    s = random.normal(size=(8, 4, 25))
    ds = random.normal(size=(4, 8, 4, 25))
    c, jac = jax.jit(optics)(None, x, dirs, s, ds)
    kw = dict(atol=1.0e-6, rtol=1.0e-6)
    np.testing.assert_allclose(c, project(None, x, s), **kw)
    expected = ds * x[None, :, 0, None, None]
    expected[0] += s
    np.testing.assert_allclose(jac[:4], expected, **kw)
    np.testing.assert_allclose(jac[4], np.broadcast_to(x[:, 5, None, None], c.shape), **kw)
    np.testing.assert_allclose(jac[5], np.broadcast_to(x[:, 4, None, None], c.shape), **kw)
    wide = optics(None, jnp.array(x), jnp.array(dirs), jnp.array(s), jnp.array(ds), pairs=False)
    np.testing.assert_allclose(jac, wide[1], **kw)
    assert optics(None, x, None, s, None)[1] is None


def test_timing_does_not_count_score_twice():
    base = dict(total_s=10.0, evolution_s=3.0, score_s=1.0, peak_bytes=2**20)
    old = costs([dict(**base, prepare_s=2.0, finish_s=5.0)] * 4, 2)
    new = costs([dict(**base, projection_s=6.0)] * 4, 2)
    assert old["timings"]["projection"]["mean_s"] == 4
    assert new["timings"]["inputs"]["mean_s"] == 0
    for r in (old, new):
        assert r["points_per_s"] == 0.8 and r["timings"]["theory"]["mean_s"] == 9
        assert r["timings"]["residual"]["max_s"] == 0
    with pytest.raises(ArithmeticError):
        costs([dict(**base, projection_s=7.0)] * 4, 2)
