"""Check numerical regime selection, event carries, balanced timing and attribution."""

from itertools import permutations
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from .phase_precision import CONFIGS, PHASES, PhasePrecision, balanced_order, bind


def test_contract_and_policies(monkeypatch):
    modax = pytest.importorskip("modax")
    monkeypatch.setattr(modax, "precision", "single")
    initial = SimpleNamespace(shape=(1, 16, 200, 103))

    def dispatch(tab, state, **kw):
        return kw

    args = dict(lu="fp64", split_quotients=False, constants=1, tighten=1.0)
    assert bind(dispatch, None) is dispatch
    assert bind(dispatch, dispatch)(None, initial, **args)["value_ffi"] is dispatch
    with pytest.raises(ValueError):
        PhasePrecision(dispatch, "xds")
    for code in CONFIGS:
        read = bind(dispatch, PhasePrecision(dispatch, code))
        for mode, key in zip(code, PHASES, strict=True):
            result = read(None, initial, phase=key, **args)
            assert result["lu"] == ("fp64" if mode == "d" else "fp32")
            assert result["split_quotients"] == (mode == "s")
            assert (result.get("value_ffi") is dispatch) == (mode == "d")
        with pytest.raises(ValueError):
            read(None, SimpleNamespace(shape=(5,)), phase=2, **args)
    monkeypatch.setattr(modax, "precision", "double")
    with pytest.raises(ValueError):
        read(None, initial, phase=2, **args)


def test_mixed_scan_shapes(monkeypatch):
    modax = pytest.importorskip("modax")
    from . import reader
    from .evolution import Options, solve
    from .double_image import dimensions

    seen = []

    def specialization(directions, stage_loop, fused, lu, compact, phase, *args):
        seen.append((phase, lu))
        return len(dimensions(phase)["outputs"]), None

    def stats(joint):
        return {
            key: jnp.ones(len(joint), jnp.int32)
            for key in ("accepted_steps", "rejected_steps", "loop_steps")
        }

    def single(n, joint, t, *args, **kwargs):
        return joint.astype(jnp.float32), jnp.zeros((*t.shape, 1, n), jnp.float32), stats(joint)

    def double(phase, joint, t, *args):
        n = len(dimensions(phase)["outputs"])
        return joint, jnp.zeros((*t.shape, 1, n), jnp.float64), stats(joint)

    monkeypatch.setattr(modax, "precision", "single")
    monkeypatch.setattr(reader, "_specialization", specialization)
    monkeypatch.setattr(reader, "_run", single)
    options = Options(compact=True, early_system=True, drop_frozen=True, scan_phases=True)
    with jax.enable_x64():
        fn = solve(
            np.geomspace(1e-5, 4.0, 200), 16, options, value_ffi=PhasePrecision(double, "sds")
        )
        table, start, initial, saves = [
            jax.ShapeDtypeStruct((1, 16, *dims), jnp.float64)
            for dims in [(10254, 64), (200,), (200, 103), (500,)]
        ]
        h, flags, work = jax.eval_shape(fn, table, start, start, initial, saves)
    assert h.dtype == jnp.float64
    assert h.shape == (1, 16, 200, 500, len(reader.KEEP))
    assert flags.shape == (16, 200, 4) and work.shape == (16, 200, 4, 3)
    assert seen == [("early", "fp32"), ("early", "fp32"), (2, "fp64"), (3, "fp32")]


def test_balanced_order_and_interaction_algebra():
    from .regime_report import audit, decomposition

    rows = [balanced_order(i) for i in range(8)]
    assert all(set(rank) == set(CONFIGS) for rank in zip(*rows, strict=True))
    assert all(
        sum(row.index(a) < row.index(b) for row in rows) == 4 for a, b in permutations(CONFIGS, 2)
    )
    record = dict(trials=10, phase_trials=[6, 1, 2, 1], rejected=1, phase_rejected=[1, 0, 0, 0])
    logs = {
        str(i): dict(order=balanced_order(i), **dict.fromkeys(CONFIGS, record)) for i in range(16)
    }
    assert len(audit(dict(calls=logs))) == 8
    logs["4"]["order"] = rows[2]
    with pytest.raises(ValueError):
        audit(dict(calls=logs))
    scores = {}
    for key in CONFIGS:
        a, b, c = (letter == "s" for letter in key)
        scores[key] = np.array([100 + 2 * a - 3 * b + 5 * a * c - 2 * a * b * c, 7 - b])
    result = decomposition(scores)
    np.testing.assert_array_equal(result["sds"], [5, 0])
    np.testing.assert_array_equal(result["sss"], [-2, 0])
    np.testing.assert_array_equal(result["dsd"], [-3, -1])


def test_phase_counters():
    from .regime_endpoints import counters

    w = np.ones((2, 3, 4, 3), np.int32)
    status = np.broadcast_to(np.array([0, 8, 4, 500]), (2, 3, 4))
    r = counters(status, w)
    assert r["trials"] == 48 and r["phase_rejected"] == [6] * 4
    w[0, 1, 2, 1] = 0
    with pytest.raises(AssertionError):
        counters(status, w)


def test_single_value_reader_does_not_require_double_compilation():
    assert PhasePrecision(None, "sss").record() == dict(pre_fluid="s", fluid="s", streaming="s")
    for mode in set(CONFIGS) - {"sss"}:
        with pytest.raises(ValueError):
            PhasePrecision(None, mode)


@pytest.mark.parametrize("mode", ["dss", "sss"])
def test_replay_cannot_silently_upgrade_experimental_results(mode):
    from .double_launch import TARGET
    from .phase_precision import policy
    from .stream_analysis import sky_source, validate_split

    label = sky_source(True, {"storage": "float32"}, mode)
    assert label.endswith("-table32-" + mode)
    nominal = dict(source_sha256=TARGET, max_step=0.03, saves="selection")
    s = dict(
        phase_precision=mode,
        endpoint="modax Rodas5P " + mode.upper(),
        diagnostic_precision=True,
        ode_precision=mode,
        kernel=nominal,
        pilot_bank={"id": 1},
        pilot_kicks=True,
        external_ode=True,
        value_group_size=16,
        endpoint_sky="ordered-combined",
        common_grid={"storage": "float32"},
        target_options=dict(lu="per-regime", precision_by_system=policy(mode)),
        precision_by_system=policy(mode),
    )
    if mode == "dss":
        s["double_build"] = dict(precision="double", kernel=nominal)
    validate_split(s)
    for change in (
        dict(phase_precision=None),
        dict(diagnostic_precision=False),
        dict(ode_precision="double"),
        dict(kernel=dict(nominal, max_step=0.1)),
        dict(common_grid={"storage": "float64"}),
        dict(precision_by_system=policy("ddd")),
        dict(value_group_size=8),
        dict(pilot_bank=None),
    ):
        with pytest.raises(ValueError):
            validate_split({**s, **change})
    if mode == "dss":
        del s["double_build"]
    else:
        s["double_build"] = dict(precision="double", kernel=nominal)
    with pytest.raises(ValueError):
        validate_split(s)
