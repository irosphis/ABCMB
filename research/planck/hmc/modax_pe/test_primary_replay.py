"""Verify row provenance, order balancing and reuse across projection and precision choices."""

from collections import Counter
from itertools import chain
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest
from projection import common_grid

from .endpoint_batch import validate_rows
from .primary_replay import LAYOUTS, WARMUP, schedule


def test_grouping_preserves_chains_and_rounds():
    x = np.arange(36 * 32 * 27, dtype=float).reshape(36, 32, 27)
    f = x[..., :4].copy()
    ids = np.arange(97, 378, 8)
    rows, components = validate_rows(x, f, ids, population=True)
    assert rows.shape == (72, 16, 27)
    for i in range(36):
        np.testing.assert_array_equal(rows[2 * i : 2 * i + 2].reshape(32, 27), x[i])
        np.testing.assert_array_equal(components[2 * i : 2 * i + 2].reshape(32, 4), f[i])
    for invalid in (ids[::-1], ids + 1, ids[:-1]):
        with pytest.raises(ValueError):
            validate_rows(x, f, invalid, population=True)
    with pytest.raises(ValueError):
        validate_rows(x, f, ids, population=False)
    f[0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        validate_rows(x, f, ids, population=True)


def test_projection_pairs_are_balanced_after_warmup():
    records = [schedule(i) for i in range(WARMUP, 72)]
    for group in records:
        assert sorted(angular for _, seq in group for angular in seq) == sorted(
            chain.from_iterable(LAYOUTS.values())
        )
    for i in range(3):
        assert set(Counter(g[i][0] for g in records).values()) == {20}
    for code, methods in LAYOUTS.items():
        for i in range(len(methods)):
            freq = Counter(dict(g)[code][i] for g in records)
            assert freq == {k: 60 // len(methods) for k in methods}

    neighbors = Counter()
    for group in records:
        order = dict(group)["sss"]
        neighbors.update(zip(order, order[1:]))
    assert len(neighbors) == 12 and set(neighbors.values()) == {15}


def test_one_radial_construction_per_set_of_angles(monkeypatch):
    count = []
    chi = jnp.array([3.0, 2.0, 1.0])
    item = jnp.ones((2, 3), dtype=jnp.float32)

    def radial(*args, **kw):
        count.append(kw["store_single"])
        return (1,), SimpleNamespace(chi=chi, tables=(item,))

    monkeypatch.setattr(common_grid.shared_sky, "build", radial)
    monkeypatch.setattr(common_grid.long_waves, "make", lambda *a, **kw: (1, 2))
    monkeypatch.setattr(common_grid.moving_angles, "build", lambda ss, tag, *a, **kw: tag)
    monkeypatch.setattr(common_grid, "projector", lambda *a, **kw: a[4])
    context = object()
    calls, arrays, info = common_grid.build_many(
        None, None, chi, chi, methods=("combined", "offset"), context=context, single_tables=True
    )
    assert count == [True]
    assert calls == {"combined": "combined", "offset": "offset"}
    assert arrays[0].tables[0] is item and arrays[1] is context
    assert info["table_bytes"] == item.nbytes
    assert info["methods"] == ("combined", "offset")
    for invalid in (("combined", "factored"), ("offset", "bad"), ("offset", "offset"), ()):
        with pytest.raises(ValueError):
            common_grid.build_many(None, None, chi, chi, methods=invalid, context=context)
    assert count == [True]
    one, _, single = common_grid.build(None, None, chi, chi, context=context, single_tables=True)
    assert one == "combined" and single["method"] == "combined" and "methods" not in single


def test_angular_times_share_warm_groups():
    from .primary_report import angular_cost

    def times(seconds):
        return {"project_score_s": seconds}

    calls = {
        str(i): dict(corrected=times(1.2), offset=times(1.0), batch=times(0.5))
        for i in range(WARMUP, 72)
    }
    calls["71"]["batch"] = times(2.0)
    result = angular_cost(dict(completed=72, calls=calls))
    assert result["offset_over_batch"]["median"] == 2
    assert result["offset_over_batch"]["improved"] == 59
    assert result["corrected_over_batch"]["count"] == 60


def test_wave_layouts_compare_one_sss_history_in_balanced_order():
    from projection.source_product import PRODUCTS
    from .primary_report import angular_cost

    systems = {"sss": tuple(PRODUCTS)}
    order = [dict(schedule(i, systems))["sss"] for i in range(WARMUP, 72)]
    neighbors = Counter(pair for v in order for pair in zip(v, v[1:]))
    assert len(neighbors) == 12 and set(neighbors.values()) == {15}
    times = {k: {"project_score_s": float(4 - i)} for i, k in enumerate(PRODUCTS)}
    log = dict(
        common=dict(channel_products=list(PRODUCTS)),
        completed=72,
        calls={str(i): times for i in range(72)},
    )
    pairs = angular_cost(log)
    assert len(pairs) == 6
    assert pairs["batch_over_joined32"]["median"] == 4.0
    assert pairs["separate32_over_joined32"]["improved"] == 60


def test_residual_changes_keep_balanced_order():
    from .primary_report import angular_cost
    from .residual_replay import METHODS

    orders = [dict(schedule(i, {"sss": METHODS}))["sss"] for i in range(WARMUP, 72)]
    counts = Counter(pair for v in orders for pair in zip(v, v[1:]))
    assert len(counts) == 12 and set(counts.values()) == {15}
    log = dict(
        common=dict(residual_methods=list(METHODS)),
        completed=72,
        calls={
            str(i): {key: dict(project_score_s=4.0 - METHODS.index(key)) for key in order}
            for i, order in enumerate(orders, WARMUP)
        },
    )
    pairs = angular_cost(log)
    assert len(pairs) == 6
    assert pairs["separate32_over_time224"]["median"] == 4 / 3
    assert pairs["time224_over_residual"]["improved"] == 60
    assert pairs["residual_over_window"]["median"] == 2


@pytest.mark.parametrize("wide", [False, True])
def test_batch_producer_and_ode_ownership(monkeypatch, tmp_path, wide):
    """Exercise the replay entry point through the choice of thermal producer."""
    import endpoint
    import modax
    import target
    import boltzmann
    from research.planck.hmc.operator.device import stages
    from . import endpoint_batch as batch, step_limit, thermal_workers

    inputs = np.ones((1, 16, 27))
    args = SimpleNamespace(out=tmp_path, data=tmp_path, inputs=None)
    model = SimpleNamespace(PE=SimpleNamespace(k_axis_perturbations=np.arange(200)))
    monkeypatch.setattr(modax, "set_precision", lambda value: None)
    monkeypatch.setattr(batch, "begin", lambda *args: {})
    monkeypatch.setattr(batch, "read", lambda *a, **kw: (inputs, None, np.arange(1), "sample"))
    monkeypatch.setattr(batch, "snapshot", lambda *args: None)
    monkeypatch.setattr(target, "build_target", lambda *args: ([], None, None, None, None))
    monkeypatch.setattr(step_limit, "describe", lambda: dict(max_step=0.03, saves="selection"))
    monkeypatch.setattr(stages, "interfaces", lambda *a: (None, None))
    monkeypatch.setattr(batch.pipeline, "prepare_pairs", lambda *a: None)
    monkeypatch.setattr(boltzmann, "stages", lambda *a, **k: (None, (None, None, None)))

    def construct(rows, *args, **kwargs):
        assert rows.shape == (2, 6) and kwargs["atomic_rates"]
        external = kwargs.get("external_ode", False)
        model.PE.jac_structure = None if external else object()
        return SimpleNamespace(model=model, external_ode=external)

    def parallel(m, rows):
        assert m.PE.jac_structure is None
        assert rows.shape == (16, 6)
        return ("wide", None), {}

    monkeypatch.setattr(endpoint, "Endpoint", construct)
    monkeypatch.setattr(thermal_workers, "parallel_background", parallel)
    monkeypatch.setattr(batch, "paired_background", lambda *a, **k: (("pairs", None), {}))
    r = batch.prepare_batch(
        args, refinement=False, phase_comparison=True, population=True, wide_thermal=wide
    )
    assert r[0]["external_ode"] == wide
    assert r[7] == ("wide" if wide else "pairs")
    if wide:
        assert r[0]["endpoint_thermal"]["rows_per_worker"] == 8
