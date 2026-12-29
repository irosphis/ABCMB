"""Measure three hierarchy choices with controlled host inputs and no device dependency."""

import json
from collections import Counter

import jax.numpy as jnp
import numpy as np
import pytest

from . import regime_cost
from .compare_pipeline import regime_summary


def test_balanced_schedule():
    keys = ("union", "early", "budget")
    table = [regime_cost.order(i, keys) for i in range(6)]
    assert len(set(table)) == 6
    for column in zip(*table, strict=True):
        assert Counter(column) == {k: 2 for k in keys}


@pytest.mark.parametrize(
    "dynamics,affine,rolled",
    [
        (False, False, False),
        (True, False, False),
        (False, True, False),
        (False, True, True),
        (False, True, "coupled"),
        (False, True, "selected"),
        (False, True, "fields"),
        (False, True, "window"),
        (False, False, "ordering"),
        (False, False, "storage"),
    ],
)
def test_profile(monkeypatch, tmp_path, dynamics, affine, rolled):
    pytest.importorskip("modax")
    from . import evolution, reader

    opts = evolution.Options(drop_frozen=True, compact=True, max_directions_per_thread=1)
    from dataclasses import replace

    if rolled in ("coupled", "selected", "fields", "window"):
        opts = replace(opts, early_system=True)
    if affine:
        choices = dict(coloured=replace(opts, colour_control=True), direct=opts)
        if rolled:
            choices["rolled"] = replace(opts, stage_loop=True, fused=False)
            if rolled in ("coupled", "selected", "fields", "window"):
                choices["coupled"] = choices["rolled"]
                if rolled in ("fields", "window"):
                    choices["fields"] = choices["coupled"]
                    choices["coupled"] = replace(choices["fields"], repeat_control=True)
                if rolled in ("selected", "fields", "window"):
                    choices["full_saves"] = replace(choices["coupled"], full_saves_control=True)
                if rolled == "window":
                    choices["window"] = replace(choices["fields"], window_control=True)
                choices["rolled"] = replace(choices["rolled"], nested_control=True)
    elif rolled in ("ordering", "storage"):
        opts = replace(opts, early_system=True, stage_loop=False, fused=True)
        choices = regime_cost.ordering_options(opts, storage=rolled == "storage")
        assert choices["native"] == opts
        assert choices["combined"] == replace(opts, directed_control=True, window_control=True)
    elif dynamics:
        opts = replace(opts, split_quotients=True)
        choices = regime_cost.dynamics_options(opts)
        assert choices["quiet"].quiet_prefix == (120, 120, 55, 0)
        assert choices["radiation"].time_axis == "radiation"
    else:
        choices = regime_cost.options(opts)
        assert choices["union"] == opts
        assert choices["budget"].sensitivity_budget == 330
        assert choices["budget"].max_directions_per_thread is None
    if not affine and rolled not in ("ordering", "storage"):
        assert choices["early"].early_system
    calls = []
    t = (3.0, 2.0, 2.5, 1.5, 1.875, 1.875, 1.25)

    def solve(k, batch, config):
        i = list(choices.values()).index(config)
        return lambda v, **kw: v + i

    monkeypatch.setattr(evolution, "solve", solve)
    monkeypatch.setattr(reader, "gpu_resources", lambda *a: dict(grid=(np.int32(8), 1, 1)))

    def mock(i):
        return dict(
            grad=jnp.ones((8, 27)),
            jac=jnp.ones((6, 8, 4, 3)),
            parts=jnp.ones((8, 4)) + i * 0.1,
            c=jnp.ones((8, 4, 3)),
            stats=jnp.tile(jnp.array([0, 8, 4, 500]), (8, 2, 1)),
            work=jnp.ones((8, 2, 4, 3), dtype=jnp.int32),
        )

    def consume(y, host, fn):
        assert y is host
        index = int(fn(jnp.int32(0)))
        calls.append(index)
        return mock(index), dict(evolution_s=t[index], peak_bytes=2**20)

    log = dict(scales=[1.0] * 27, kernel={"stages": "rolled"} if rolled else {})
    if rolled in ("coupled", "selected", "fields", "window"):
        log["kernel"]["coupling"] = "early_channels"
    if rolled in ("selected", "fields", "window"):
        log["kernel"]["saves"] = "selection"
    if rolled in ("fields", "window"):
        log["kernel"]["stage_fields"] = "repeated_time"
    if rolled == "window":
        log["kernel"]["ceiling_scope"] = "probe"
    if rolled in ("ordering", "storage"):
        log["kernel"] = dict(saves="selection", ordering="probe", ceiling_scope="probe")
        if rolled == "storage":
            log["kernel"]["stage_storage"] = "probe"
    regime_cost.profile(
        tmp_path,
        log,
        np.zeros((6, 8, 27)),
        np.zeros((6, 8, 3)),
        np.ones(2),
        opts,
        lambda x: x,
        consume,
        lambda _: None,
        [mock(0) for _ in range(6)],
        lambda y, c, jac: jnp.zeros_like(y),
        dynamics=dynamics,
        affine=affine,
        ordering=rolled in ("ordering", "storage"),
    )
    if rolled in ("ordering", "storage"):
        trace = log["ordering"]
        arms = regime_summary(trace, ordering=True)["arms"]
        assert len(calls) == 7 * len(choices)
        if rolled == "storage":
            assert arms["together"]["paired_against"] == "combined"
            assert arms["slots"]["paired_against"] == "native"
        assert arms["directed"]["paired_median_speedup"] == 1.5
        assert arms["combined"]["paired_against"] == "window"
        assert arms["combined"]["paired_median_speedup"] == 2.5 / 1.5
        trace["settings"]["combined"]["tighten"] = 0.9
        with pytest.raises(ValueError, match="ordering"):
            regime_summary(trace, ordering=True)
        return
    if affine:
        trace = log["jacobians"]
        if rolled:
            assert len(calls) == 7 * len(choices)
        else:
            assert calls == [0, 1] + [0, 1, 1, 0] * 3
        assert len(list(tmp_path.glob("*.npz"))) == 6 * len(choices)
        result = regime_summary(trace, affine=True)["arms"]
        assert result["direct"]["paired_median_speedup"] == 1.5
        if rolled:
            assert result["rolled"]["paired_median_speedup"] == 1.2
            if rolled in ("coupled", "selected", "fields", "window"):
                assert result["coupled"]["paired_median_speedup"] == 2.0
                if rolled in ("selected", "fields", "window"):
                    assert result["full_saves"]["paired_median_speedup"] == 0.8
                if rolled in ("fields", "window"):
                    assert result["fields"]["paired_median_speedup"] == 0.8
                if rolled == "window":
                    assert result["window"]["paired_median_speedup"] == 1.5
                permutations = [regime_cost.order(i, tuple(choices)) for i in range(6)]
                for a in choices:
                    for b in choices:
                        if a != b:
                            assert sum(p.index(a) < p.index(b) for p in permutations) == 3
        trace["settings"]["direct"]["tighten"] = 0.1
        with pytest.raises(ValueError, match="identical"):
            regime_summary(trace, affine=True)
        return
    assert len(calls) == 21
    assert len(list(tmp_path.glob("*.npz"))) == 18
    trace = log["dynamics" if dynamics else "regimes"]
    result = regime_summary(trace, dynamics=dynamics)["arms"]
    json.dumps(result, allow_nan=False)
    _, second, third = choices
    assert result[second]["paired_median_speedup"] == 1.5
    assert result[third]["paired_median_speedup"] == (1.2 if dynamics else 0.8)
    assert result[second]["lowE_changes"] == 48
    assert result[third]["physical_attempts"] == 768
    trace["runs"][2]["early"]["attempts"] += 1
    with pytest.raises(ArithmeticError):
        regime_summary(trace, dynamics=dynamics)
