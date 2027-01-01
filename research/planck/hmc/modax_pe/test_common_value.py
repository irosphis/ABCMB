"""Check the optional rescaled endpoint at and beyond its support."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from .common_value import choose, audit


def test_moving_fallback_is_local_and_does_not_hide_errors():
    def run(ratio, a, b):
        return choose(ratio, 0.06, lambda: a, lambda: b)

    f = jax.jit(run)
    ratio = jnp.array([1.0, 0.88, 1.09, 1.04, jnp.nan, -1.0])
    hi = jnp.broadcast_to(
        jnp.array([1.0, jnp.nan, 2.0, jnp.nan, 1.0, 1.0])[:, None, None], (6, 4, 6)
    )
    native = jnp.ones_like(hi) * 4.0
    q = f(ratio, hi, native)
    assert np.all(q[0] == 1.0) and np.all(q[1:3] == 4.0)
    assert np.all(np.isnan(q[3:]))
    # Dispatching a different row's fallback cannot change this row.
    interior = f(jnp.ones(6), hi, native)
    np.testing.assert_array_equal(q[0], interior[0])
    with pytest.raises(ValueError):
        choose(ratio[:, None], 0.06, lambda: hi, lambda: native)


def test_coverage_includes_rejected_locations():
    info = dict(storage="float64", schedule=dict(margin=0.06, radials=3))
    s = np.array([[[1.0, 1.3]], [[0.8, 1.0]]])
    result = audit(s, info, 2, 2)
    assert result["moving_fallback"] == 2 and result["fallback_per_chain"] == [1, 1]
    with pytest.raises(ValueError):
        audit(s[0], info, 2, 2)
    s[0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        audit(s, info, 2, 2)


def test_alternate_table_record_and_native_fallback():
    from projection.shared_sky import Reference
    from projection.common_grid import storage_info
    from .common_endpoints import cheaper_storage

    t = jnp.linspace(-2.4, 0.7, 24, dtype=jnp.float64).reshape(1, 1, 3, 8)
    grid = Reference(jnp.arange(8.0), jnp.ones(8), (t, -t))
    master = storage_info(grid, False)
    assert master["master_table_bytes"] == master["table_bytes"] == 2 * t.nbytes
    alt, _, _ = cheaper_storage((grid, None, None))
    info = dict(storage_info(alt, True), schedule=dict(margin=0.06, radials=3))
    assert info["largest_master_tile_bytes"] == t.nbytes
    assert info["master_table_bytes"] == master["master_table_bytes"]
    assert alt.chi is grid.chi and alt.measure is grid.measure
    assert info["storage"] == "float32" and info["table_bytes"] == t.nbytes
    np.testing.assert_array_equal(alt.tables[0], np.asarray(t).astype(np.float32))
    result = audit(np.array([[[0.9, 1.0]]]), info, 1, 2)
    assert result["table_dtype"] == "float32" and result["fallback_per_chain"] == [1, 0]
    with pytest.raises(ValueError):
        storage_info(alt, False)
    info["table_bytes"] += 1
    with pytest.raises(ValueError, match="size"):
        audit(np.array([[[1.0]]]), info, 1, 1)


def test_contour_labels_distinguish_discretizations():
    from reference.contours import CAPTION
    from .stream_analysis import sky_source

    names = [sky_source(False, None), sky_source(True, None)]
    for storage in ("float64", "float32"):
        names.append(sky_source(True, {"storage": storage}))
    assert len({CAPTION[k] for k in names}) == 4
    assert "FP64" in CAPTION[names[2]] and "FP32 tables" in CAPTION[names[3]]
    for split, dtype in [(False, "float64"), (True, "float16")]:
        with pytest.raises(ValueError):
            sky_source(split, {"storage": dtype})


def test_source_precision_is_local_and_recorded():
    from projection.source_product import PRODUCTS
    from .common_value import bind_products
    from .stream_analysis import sky_source
    from .thermal_values import endpoint_settings

    def raw(*args, product=None):
        return product

    grid = dict(
        storage="float32",
        schedule=dict(radials=3, margin=0.06),
        table_bytes=4,
        master_table_bytes=8,
    )
    assert bind_products(raw, grid, False) is raw and "source_products" not in grid
    local = bind_products(raw, grid, True)
    assert local(None) is PRODUCTS["separate32"] and raw() is None
    assert grid["source_products"] == "separate32"
    for p in (True, False):
        for u in (True, False):
            grid["endpoint_thermal"] = endpoint_settings(opacity=p, thermal_lu=u)
            label = sky_source(True, grid, "sss", "quintic")
            assert (
                label.endswith("-source32") and ("-opacity" in label) == p and ("-lu" in label) == u
            )
    audit(np.ones((1, 1, 2)), grid, 1, 2)
    for bad in (dict(grid, storage="float64"), dict(grid, source_products="joined32")):
        with pytest.raises(ValueError, match="source product"):
            audit(np.ones((1, 1, 2)), bad, 1, 2)
    for wrong in (dict(grid, storage="float64"), dict(grid, schedule=dict(radials=2))):
        with pytest.raises(ValueError, match="FP32 radial"):
            bind_products(raw, wrong, True)


def test_source_products_require_shared_fp32_tables():
    import argparse
    from types import SimpleNamespace
    from .endpoint_plan import check_spline

    parser = argparse.ArgumentParser()
    args = SimpleNamespace(
        primary_spline=None, fp32_source_products=True, endpoint_sky="ordered-combined"
    )
    for common, storage in [(False, False), (True, False), (False, True)]:
        args.common_grid, args.single_tables = common, storage
        with pytest.raises(SystemExit):
            check_spline(parser, args)
    args.common_grid = args.single_tables = True
    check_spline(parser, args)


def test_time_basis_identity_and_storage():
    from projection import time_panels
    from .stream_analysis import sky_source
    from .common_value import bind_products
    from .endpoint_plan import check_spline
    import argparse
    from types import SimpleNamespace

    blocks = [(192 * i, 192 * (i + 1), 0 if i < 2 else 122, 184, 130) for i in range(13)]
    info = dict(time_panels.metadata(blocks), tiles=blocks, schedule=dict(margin=0.06, radials=3))
    with pytest.raises(ValueError):
        bind_products(lambda: None, info, False)
    bind_products(lambda: None, info, True)
    assert sky_source(True, info, "sss", "quintic").endswith("-source32-time224")
    assert audit(np.ones((1, 1, 4)), info, 1, 4)["proposals"] == 4
    for bad in (
        dict(info, time_projection=None),
        dict(info, time_projection=dict(info["time_projection"], columns=100)),
        dict(info, table_bytes=info["table_bytes"] + 4),
        dict(info, tiles=blocks[1:]),
        dict(info, source_products=None),
    ):
        with pytest.raises(ValueError):
            audit(np.ones((1, 1, 4)), bad, 1, 4)
    with pytest.raises(SystemExit):
        check_spline(argparse.ArgumentParser(), SimpleNamespace(time_panels=True))


def test_lensing_range_and_fallback_are_distinct():
    from types import SimpleNamespace
    from projection import angular
    from .common_value import check_residual, residual_context
    from .stream_analysis import sky_source

    mu, w = np.polynomial.legendre.leggauss(96)
    ss = SimpleNamespace(
        lensing_mus=jnp.asarray(np.r_[mu, 1.0]),
        lensing_ws=jnp.asarray(np.r_[w, 0.0]),
        lensing_ells=jnp.arange(2, 64),
        l_top=63,
    )
    native = angular.geometry(ss, block=8)
    info = dict(method="offset-batch", storage="float32", schedule=dict(radials=3))
    assert residual_context(ss, native, None, info["method"]) == ((), None)
    for fraction, tag in ((1.0, "full"), (0.125, "eighth")):
        extra, rec = residual_context(ss, native, fraction, info["method"])
        if fraction == 1.0:
            assert extra == () and rec["table_bytes"] == native[0].nbytes
        else:
            assert extra[0].nbytes == rec["table_bytes"] < native[0].nbytes
            assert isinstance(extra, angular.CorrectionGeometry)
        grid = dict(info, lens_residual=rec)
        assert check_residual(grid) == fraction
        assert sky_source(True, grid, "sss", "quintic").endswith("-lens-" + tag)
        for change in (dict(weighting="unknown"), dict(weights_sha256=""), dict(fraction=0.5)):
            with pytest.raises(ValueError):
                check_residual(dict(grid, lens_residual=dict(rec, **change)))
    with pytest.raises(ValueError):
        residual_context(ss, native, 0.125, "combined")
    with pytest.raises(ValueError):
        residual_context(ss, angular.CorrectionGeometry(*native), 1.0, "offset-batch")


def test_lens_residual_requires_named_batch():
    import argparse
    from types import SimpleNamespace
    from .endpoint_plan import check_spline

    parser = argparse.ArgumentParser()
    opts = dict(
        primary_spline=None,
        common_grid=True,
        endpoint_sky="ordered-offset-batch",
        lens_residual=1.0,
    )
    check_spline(parser, SimpleNamespace(**opts))
    for patch in (
        dict(common_grid=False),
        dict(endpoint_sky="ordered-offset"),
        dict(lens_residual=0.2),
    ):
        with pytest.raises(SystemExit):
            check_spline(parser, SimpleNamespace(**dict(opts, **patch)))


@pytest.mark.parametrize("name", ["compact", "disco"])
def test_opt_in_lens_profile(name):
    import argparse
    from types import SimpleNamespace
    from projection import compact_projector, time_panels, ray_bands
    from .endpoint_plan import check_spline, spline_option
    from .common_value import check_profile, check_products

    parser = argparse.ArgumentParser()
    spline_option(parser)
    args = parser.parse_args(["--projection-profile", name])
    args.endpoint_sky = "native"
    check_spline(parser, args)
    assert args.endpoint_sky == "ordered-offset-batch"
    assert args.primary_spline == "quintic" and args.common_grid
    assert args.single_tables and args.fp32_source_products
    assert args.time_panels == (name == "compact")
    for change in (
        dict(lens_residual=0.125),
        dict(primary_spline="weighted"),
        dict(endpoint_sky="ordered-sweep"),
    ):
        with pytest.raises(SystemExit):
            check_spline(parser, SimpleNamespace(**dict(vars(args), **change)))

    blocks = [(i * 192, (i + 1) * 192, 122, 184, 127) for i in range(13)]
    info = time_panels.metadata(blocks)
    if name == "disco":
        info = ray_bands.metadata(
            blocks, [(0, 125)] * 13, dict(late_index=245, last_scattering=13872.0)
        )
    record = dict(
        name=name,
        angular=compact_projector.metadata(),
        weights_sha256="e" * 64,
        matter="local-cubic",
    )
    info.update(
        method="offset-batch",
        tiles=blocks,
        source_products="separate32",
        long_count=0,
        projection_profile=record,
    )
    assert check_profile(info) == name and check_products(info) == "separate32"
    for change in (
        dict(long_count=128),
        dict(lens_residual={}),
        dict(projection_profile=dict(record, name="other")),
    ):
        with pytest.raises(ValueError):
            check_profile(dict(info, **change))
    with pytest.raises(ValueError):
        check_products(dict(info, table_bytes=info["table_bytes"] + 1))
