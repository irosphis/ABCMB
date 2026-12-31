"""Independent guard and provenance tests for the value-only producer."""

import argparse
from types import SimpleNamespace

import pytest

from . import thermal_values
from .endpoint_plan import check_spline
from .stream_analysis import sky_source, thermal_contract


def test_native_clock_routing(monkeypatch):
    calls = []

    def pre(fields):
        calls.append("expansion")
        return SimpleNamespace(recomb_inputs=fields)

    model = SimpleNamespace(
        PE=SimpleNamespace(jac_structure=None),
        specs={"bbn_type": ""},
        _get_BG_pre_recomb_vmapped=pre,
        RecModel=object(),
        add_derived_parameters=lambda x: x,
    )

    def chemistry(_unused, h, params):
        assert h is params
        calls.append("chemistry")
        return params

    def tail(params, _bg, _rec):
        calls.append("opacity")
        return params

    def forbid_clock(*_unused):
        raise AssertionError("The opacity-only method advanced the expansion clock")

    # Inspect Python routing without compiling the numerical solvers.
    monkeypatch.setattr(thermal_values.eqx, "filter_jit", lambda f: f)
    monkeypatch.setattr(thermal_values, "activate", lambda m: m)
    monkeypatch.setattr(thermal_values, "cell_stages", lambda m, o: (forbid_clock, tail))
    monkeypatch.setattr(thermal_values, "_recomb_mapped", chemistry)
    monkeypatch.setattr(thermal_values, "stack_batch", lambda r, shard: (r, None))
    monkeypatch.setattr(thermal_values, "physical", lambda y: y)
    import numpy as np

    r = np.arange(12.0).reshape(2, 6)
    fn = thermal_values.producer(model, "opacity")
    (bg, p), d, dp = fn(r, False)
    assert bg is p and d is dp is None and calls == ["expansion", "chemistry", "opacity"]
    for x, diff in ((r, True), (r[:, :4], False)):
        with pytest.raises(ValueError):
            fn(x, diff)
    with pytest.raises(ValueError):
        thermal_values.producer(model, "other")
    model.specs["bbn_type"] = "linx"
    with pytest.raises(ValueError):
        thermal_values.producer(model, "opacity")


def test_opacity_labels_are_validated():
    thermal = thermal_values.OPACITY
    grid = dict(storage="float32", endpoint_thermal=thermal)
    record = dict(
        common_grid=grid, endpoint_thermal=thermal, external_ode=True, pilot_bank={"loaded": True}
    )
    assert thermal_contract(record) == thermal
    assert thermal_contract({}) is None
    for key, value in (
        ("common_grid", {}),
        ("endpoint_thermal", None),
        ("external_ode", False),
        ("pilot_bank", None),
    ):
        with pytest.raises(ValueError):
            thermal_contract({**record, key: value})
    wrong = {**thermal, "expansion": "gauss"}
    with pytest.raises(ValueError):
        thermal_contract(
            dict(record, common_grid=dict(grid, endpoint_thermal=wrong), endpoint_thermal=wrong)
        )
    label = sky_source(True, grid, "sss", "quintic")
    assert label == "ABCMB-split-common-grid-table32-sss-quintic-opacity"
    assert label != sky_source(True, dict(storage="float32"), "sss", "quintic")
    parser = argparse.ArgumentParser()
    args = SimpleNamespace(
        primary_spline=None, panel_opacity=True, common_grid=False, endpoint_sky="ordered-offset"
    )
    with pytest.raises(SystemExit):
        check_spline(parser, args)
    args.common_grid = True
    check_spline(parser, args)


@pytest.mark.parametrize("opacity", [False, True])
def test_lu_is_separate_from_opacity(opacity):
    settings = thermal_values.endpoint_settings(opacity=opacity, thermal_lu=True)
    assert (settings["opacity"] == "gauss") == opacity
    assert (settings["saha"] == "panels") == opacity
    grid = dict(storage="float32", endpoint_thermal=settings)
    report = dict(
        common_grid=grid, endpoint_thermal=settings, external_ode=True, pilot_bank={"loaded": True}
    )
    assert thermal_contract(report) == settings
    suffix = "-opacity-lu" if opacity else "-lu"
    assert (
        sky_source(True, grid, "sss", "quintic")
        == "ABCMB-split-common-grid-table32-sss-quintic" + suffix
    )
    invalid = dict(settings, chord="unpivoted")
    with pytest.raises(ValueError, match="Unsupported thermal"):
        thermal_contract(
            dict(report, common_grid=dict(grid, endpoint_thermal=invalid), endpoint_thermal=invalid)
        )
    with pytest.raises(SystemExit):
        check_spline(argparse.ArgumentParser(), SimpleNamespace(thermal_lu=True, common_grid=False))


def test_thermal_worker_provenance():
    settings = thermal_values.endpoint_settings(opacity=True, thermal_lu=True, batch_width=8)
    grid = dict(storage="float32", endpoint_thermal=settings)
    report = dict(
        common_grid=grid,
        endpoint_thermal=settings,
        external_ode=True,
        pilot_bank={"loaded": True},
        value_group_size=16,
        host_workers=2,
    )
    assert thermal_contract(report) == settings
    assert sky_source(True, grid, "sss", "quintic").endswith("-opacity-lu-batched")
    for n in (0, 1, 3, 4):
        with pytest.raises(ValueError):
            thermal_contract(dict(report, host_workers=n))
    with pytest.raises(ValueError):
        thermal_values.endpoint_settings(opacity=True, thermal_lu=True, batch_width=3)
    with pytest.raises(SystemExit):
        check_spline(
            argparse.ArgumentParser(), SimpleNamespace(thermal_batches=True, thermal_lu=True)
        )
