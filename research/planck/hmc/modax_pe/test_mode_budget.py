"""The reduced budget changes only the three low-wave KSet orders."""

from types import SimpleNamespace

import numpy as np
import pytest

from abcmb.utils import knodes
from . import mode_budget
from projection import ray_bands


def grid(name):
    x = knodes.resolve_ksets(name).fit(7.048865555577486e-06, 0.477320979961485)
    k = x.nodes()
    queries = np.linspace(k[0], k[-1], 2496)
    return SimpleNamespace(
        PE=SimpleNamespace(k_axis_perturbations=np.r_[k, np.geomspace(0.5, 4.35, 16)]),
        SS=SimpleNamespace(
            ksets=x,
            n_k_cmb=len(k),
            k_node_matrix=x.matrix(queries),
            k_axis_transfer=queries,
            lensing_ells_indices=np.arange(130),
        ),
    )


def test_high_modes_and_columns():
    full = grid(knodes.DEFAULT_DESIGN)
    small = grid(str(mode_budget.DESIGN))
    record = mode_budget.check_grids(full, small)
    assert record["164"]["counts"] == [33, 28, 28, 35, 28]
    assert record["200"]["cmb"] == 184
    for obj in (small, full):
        np.testing.assert_allclose(obj.SS.k_node_matrix.sum(axis=1), 1, rtol=1e-13, atol=1e-13)
    small.PE.k_axis_perturbations[-1] += 1e-6
    with pytest.raises(AssertionError):
        mode_budget.check_grids(full, small)


@pytest.mark.parametrize("name", list(mode_budget.SIZES))
def test_weighted_endpoint_contract(name):
    import argparse
    from .endpoint_plan import check_spline, spline_option

    parser = argparse.ArgumentParser()
    spline_option(parser)
    n = mode_budget.SIZES[name]
    args = parser.parse_args(["--evolution-profile", name])
    with pytest.raises(SystemExit):
        check_spline(parser, args)
    args.pilot_bank = "frozen.npz"
    args.endpoint_sky = "native"
    check_spline(parser, args)
    assert args.projection_profile == "disco" and args.phase_precision == "sss"
    assert args.common_grid and args.primary_spline == "quintic" and args.fp32_source_products
    for change in [dict(phase_precision="dss"), dict(projection_profile="compact")]:
        with pytest.raises(SystemExit):
            check_spline(parser, SimpleNamespace(**dict(vars(args), **change)))

    model = grid(str(mode_budget.DESIGN) if n == 164 else knodes.DEFAULT_DESIGN)
    record = mode_budget.physical_record(name, model)
    assert mode_budget.check_physical(record) == name
    if name == "combined164":
        assert record["controller"] == "guarded" and record["history_fields"] == 5
        for override in ({"history_fields": 25}, {"guard": {}}, {"controller": "weighted"}):
            with pytest.raises(ValueError):
                mode_budget.check_physical(dict(record, **override))
    elif name == "direct164":
        assert record["controller"] == "weighted" and record["history_fields"] == 5
        assert "guard" not in record
        for change in (dict(history_fields=25), dict(guard={}), dict(controller="guarded")):
            with pytest.raises(ValueError):
                mode_budget.check_physical(dict(record, **change))
        with pytest.raises(SystemExit):
            check_spline(
                parser,
                SimpleNamespace(**dict(vars(args), thermal_rodas=True, thermal_batches=True)),
            )
    else:
        with pytest.raises(ValueError):
            mode_budget.check_physical(dict(record, history_fields=5))
    with pytest.raises(ValueError):
        mode_budget.check_physical(dict(record, cmb=n))
    with pytest.raises(ValueError):
        mode_budget.check_physical(dict(record, controller="adaptive"))


def test_modes_and_schedule():
    options = mode_budget.methods("weighted")
    assert list(options.values()) == [
        ("nominal", 200),
        ("nominal", 164),
        ("weighted", 200),
        ("weighted", 164),
    ]
    with pytest.raises(ValueError):
        mode_budget.methods("nominal")

    def meta(nodes):
        tiles = [
            (i * 192, (i + 1) * 192, 0 if i < 2 else nodes - 62, nodes, 130) for i in range(13)
        ]
        return ray_bands.metadata(
            tiles, [(0, 130)] * 13, {"late_index": 245, "last_scattering": 13872.0}, cmb=nodes
        )

    assert meta(184) == meta(148)
    with pytest.raises(ValueError):
        meta(145)


def test_guarded_gradient_uses_the_full_history():
    model = grid(str(mode_budget.DESIGN))
    assert "guarded164" not in mode_budget.SIZES
    record = mode_budget.physical_record("guarded164", model)
    assert mode_budget.check_physical(record) == "guarded164"
    assert record["history_fields"] == 25 and record["controller"] == "guarded"
    with pytest.raises(ValueError):
        mode_budget.check_physical(dict(record, history_fields=5))
