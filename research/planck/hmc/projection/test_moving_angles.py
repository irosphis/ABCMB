"""Transfer to lensed spectra with explicit first-order columns on the CPU."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.interpolate import CubicSpline

from . import angular_ffi, lens_map, moving_angles, radial
from .test_angular_blocks import geometry
from .test_angular_ffi import host_launch
from .test_primordial import data


def sample():
    rows = jnp.asarray(
        [[0.022, 0.12, 0.68, 0.053, 3.04, 0.964], [0.023, 0.11, 0.70, 0.061, 3.12, 0.985]]
    )
    k = data(rows[0])[0].k[:7]
    x = jnp.log(k)
    slopes = CubicSpline(np.asarray(x), np.eye(len(x)), axis=0)(np.asarray(x), 1)
    ell = jnp.arange(2, 75)
    knots = np.linspace(2.0, 74.0, 17)
    basis = CubicSpline(knots, np.eye(len(knots)), axis=0)(np.asarray(ell))
    maps = lens_map.Maps(jnp.eye(len(x)), jnp.asarray(slopes), jnp.asarray(basis))
    ss = SimpleNamespace(
        ksets=True,
        nonlinear=False,
        k_pivot=0.05,
        n_lna_lensing=21,
        lnk_fine=x,
        n_k_cmb=len(k),
        lensing_ells=ell,
        ells=ell[:55],
        k_axis_transfer=k,
    )
    shape = jnp.asarray(np.random.default_rng(83).standard_normal((2, len(knots), len(k)))) * 0.1

    def arguments(y):
        def one(row):
            pt, z = data(row)
            return shape * jnp.exp(-row[3]) * (1 + row[2] * k), pt, *z

        return jax.vmap(one)(y)

    seeds = jnp.broadcast_to(jnp.eye(6)[:, None], (6, *rows.shape))
    args, dargs = jax.vmap(lambda v: jax.jvp(arguments, (rows,), (v,)), out_axes=(None, 0))(seeds)
    return ss, (geometry(), maps), args, dargs


@pytest.mark.parametrize(
    "method", ["factored", "separate", "fused", "sweep", "combined", "grouped", "offset"]
)
def test_transfer_to_sky(method, tmp_path, monkeypatch):
    ss, context, args, dots = sample()

    def original(context, a, da):
        def one(tr, pt, bg, p):
            raw = radial.node_spectra(ss, tr, p)
            t, te, ee, _, bb = lens_map.from_nodes(ss, context, raw, pt, bg, p)
            return jnp.pad(jnp.stack((t, ee, bb, te)), ((0, 0), (2, 0))) * (2.7255e6) ** 2

        return jax.vmap(lambda d: jax.jvp(jax.vmap(one), a, d), out_axes=(None, 0))(da)

    def implementation(count):
        call = host_launch(tmp_path, count)

        def launch(d, m, p, coeff):
            nt, _, nl, w = d.shape
            parts = (nl + angular_ffi.SPAN - 1) // angular_ffi.SPAN
            out = (nt, parts, 4 if count == 1 else 4 * (count + 2), w)
            return jax.pure_callback(
                call, jax.ShapeDtypeStruct(out, d.dtype), d, m, p, coeff, vmap_method="sequential"
            )

        return launch

    control, jac = jax.jit(original)(context, args, dots)
    from . import spline_blocks
    from .test_limber_sweep import host_launch as sweep_launch

    calls = []
    if method in ("grouped", "offset"):
        from . import angular_batch
        from .test_angular_batch import checked_launch

        def grouped(cols, *, fold, attenuation):
            assert fold == 2
            assert attenuation == ("offset" if method == "offset" else "exp")
            return checked_launch(tmp_path, cols, fold, calls, attenuation=attenuation)

        monkeypatch.setattr(angular_batch, "launcher", grouped)

    if method in ("sweep", "combined", "grouped", "offset"):
        n = ss.n_k_cmb
        edges, weights = spline_blocks.factor(np.asarray(ss.lnk_fine), np.eye(n), [(n, n)])
        compact = spline_blocks.Blocks(
            jnp.asarray(edges), tuple(jnp.asarray(w) for w in weights), context[1].multipoles
        )
        context = context[0], compact

    def build(dual):
        return moving_angles.build(
            ss,
            method,
            dual,
            launcher=None if method in ("grouped", "offset") else implementation,
            sweep_launcher=lambda rows: sweep_launch(tmp_path, rows),
        )

    single = build(False)
    joint = build(True)
    result, none = jax.jit(single)(context, args, None)
    value, deriv = jax.jit(joint)(context, args, dots)
    assert none is None
    assert result.shape == (2, 4, 57) and deriv.shape == (6, *result.shape)
    for x, y in ((result, control), (value, control), (deriv, jac)):
        assert np.isfinite(x).all()
        assert np.count_nonzero(x[..., :2]) == 0
        np.testing.assert_allclose(x, y, atol=2e-8, rtol=1e-10)
    if method in ("grouped", "offset"):
        assert len(calls) == 2 and all(c[2][0] == 2 for c in calls)
    with pytest.raises(ValueError):
        single(context, args, dots)


def test_full_angular_transforms_with_pairwise_matter_histories(tmp_path, monkeypatch):
    from . import angular_batch, spline_blocks
    from .test_angular_batch import checked_launch
    from .test_limber_sweep import host_launch as sweep_launch

    ss, (geometry, maps), args, _ = sample()
    n = ss.n_k_cmb
    edges, w = spline_blocks.factor(np.asarray(ss.lnk_fine), np.eye(n), [(n, n)])
    context = (
        geometry,
        spline_blocks.Blocks(jnp.asarray(edges), tuple(map(jnp.asarray, w)), maps.multipoles),
    )
    calls, widths = [], []
    bind = checked_launch(tmp_path, 1, 2, calls, attenuation="offset")
    sweep = sweep_launch(tmp_path, 1)
    monkeypatch.setattr(angular_batch, "launcher", lambda *_a, **_kw: bind)

    def record(*inputs):
        widths.append(inputs[-1].shape[0])
        return sweep(*inputs)

    def make(width):
        return moving_angles.build(
            ss, "offset", False, nodes=True, sweep_launcher=lambda rows: record, sweep_width=width
        )

    x = jax.tree.map(lambda a: jnp.concatenate([a] * 4), args)
    raw = jax.vmap(lambda tr, p: radial.node_spectra(ss, tr, p))(x[0], x[-1])
    x = raw * jnp.linspace(0.8, 1.1, len(raw))[:, None, None], *x[1:]
    pair = make(None)
    expected = jax.jit(
        lambda c, a: moving_angles.chunks(lambda group: pair(c, group, None)[0], 2, a)
    )(context, x)
    expected.block_until_ready()
    assert len(calls) == 4 and all(a[2][0] == 2 for a in calls)
    calls.clear()
    y, dots = jax.jit(make(2))(context, x, None)
    np.testing.assert_allclose(y, expected, atol=2e-8, rtol=1.0e-10)
    assert dots is None and len(calls) == 1 and calls[0][2][0] == 8
    assert widths and set(widths) == {2}
    for method, dual, width in (("offset", False, 0), ("combined", False, 2), ("offset", True, 2)):
        with pytest.raises(ValueError, match="batch"):
            moving_angles.build(ss, method, dual, sweep_width=width)
