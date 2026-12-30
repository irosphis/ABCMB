"""Check matched optical accounting independently of GPU timing."""

import json
import numpy as np
import pytest
from . import tail_work as tail


@pytest.mark.parametrize("labels", (tail.LABELS, *tail.COMPARISONS))
def test_reuse_and_replay(tmp_path, labels):
    x = np.random.default_rng(171).normal(size=(6, 8, 27))
    points = []

    def inputs(y):
        points.append(y)
        return np.ones(5), np.ones(5), (1, 2, 3), (), y

    def projection(h, t, bg, index):
        full = len(h) == 5
        assert (bg[1] is not None) == full and len(t) == len(h)
        c = np.zeros((8, 4, 2509))
        c[:, :, 2] = 1 + index * 1.0e-10
        return c, np.ones((6, 8, 4, 2509)) if full else None

    def score(y, c, jac):
        return c[:, :, 2], y if jac is not None else None

    def physical(y, c, jac):
        return np.zeros_like(y)

    maps = {name: i for i, name in enumerate(labels)}
    calls = {(v, k): projection for v in [False, True] for k in maps}
    log = dict(scales=np.ones(27).tolist(), names=[f"p{j}" for j in range(27)])

    # The prior is independent of the sky and must remain unchanged.
    def fixed_target(y, c, jac):
        parts, g = score(y, c, jac)
        parts[:, 3] = 0
        return parts, g

    def staged(i, h, t, bg, context, pair):
        assert context["packed"] == 0 and len(pair) == 2
        assert len(h) == 5 and np.all(pair[:, 0, 2] == 1)
        return dict(packed_s=i + 1, max_Dl=0.0, transfer_differences={k: 0.0 for k in labels[1:]})

    tail.compare(
        tmp_path,
        log,
        x,
        np.ones((6, 8, 3)),
        inputs,
        (maps, calls, {}),
        fixed_target,
        physical,
        profile=staged if labels != tail.LABELS else None,
    )
    assert len(points) == 6 and len(list(tmp_path.glob("*.npz"))) == 12 * len(labels)
    summary = tail.summarize(tmp_path, log)
    json.dumps(summary, allow_nan=False)
    if labels != tail.LABELS:
        assert summary["pair_stages"]["median"]["packed_s"] == 3.5
    assert summary["dual"][labels[-1]]["max_relative_jacobian"] == 0.0
    observed = summary["value"][labels[-1]]["vs_" + labels[0]]["delta"]["max_abs"]
    # Three likelihood components each receive the same per-arm increment.
    assert observed == pytest.approx(3 * (len(labels) - 1) * 1e-10, rel=0, abs=1e-15)


def test_split_table_sharing(monkeypatch):
    import jax
    from projection import angular
    from . import split_model

    monkeypatch.setattr(angular, "geometry", lambda _: ())
    monkeypatch.setattr(split_model, "moving", lambda *a, radial, **kw: radial)
    specs = np.array([[2.0, 3.0, 0.0, 29.71, 0.0, 28.096, 0.0, 32.773]])
    inputs, calls, setup = tail.build(
        None,
        None,
        (specs, np.ones((1, 3, 50))),
        (),
        jax.devices("cpu")[0],
        reciprocals=True,
        blocks=True,
    )
    assert tuple(inputs) == tail.BLOCKS
    assert inputs["packed"][0][-1] is inputs["ordered"][0][-1]
    assert inputs["spin"] is inputs["ordered"]
    assert set(setup["panels"]) == set(tail.BLOCKS[3:])
    assert len({calls[False, k] for k in inputs}) == 6
    for name, context in inputs.items():
        mixed = name.startswith("residual")
        assert (context[0][-1].dtype == np.uint64) == mixed
        assert calls[False, name] == calls[True, name] == (name if mixed else name + "64")


def test_combined_experiment_shares_radial_operator(monkeypatch):
    import jax
    from projection import angular
    from . import split_model

    monkeypatch.setattr(angular, "geometry", lambda _: ())
    from types import SimpleNamespace
    from projection import spline_blocks

    monkeypatch.setattr(split_model, "moving", lambda *a, **kw: kw)
    monkeypatch.setattr(spline_blocks, "build", lambda ss, multipoles: multipoles)
    maps = SimpleNamespace(multipoles=object())
    table = np.array([[2.0, 3.0, 0.0, 29.71, 0.0, 28.096, 0.0, 32.773]])
    inputs, calls, _ = tail.build(
        None,
        None,
        (table, np.ones((1, 3, 50))),
        maps,
        jax.devices("cpu")[0],
        reciprocals=True,
        blocks=True,
        include_angles=True,
    )
    assert len(tail.OPTICAL) == 12
    assert tuple(inputs) == tail.OPTICAL
    for name in tail.ANGULAR:
        assert inputs[name][0] is inputs["ordered"][0]
        if name in ("sweep", "combined"):
            assert inputs[name][1][1] is maps.multipoles
        else:
            assert inputs[name] is inputs["ordered"]
        assert calls[False, name]["radial"] == "ordered64"
        assert calls[True, name]["angle"] == (None if name == "response" else name)
        assert calls[True, name]["response"] == (name == "response")
    for i in range(0, 6, 2):
        assert tail.order(i, tail.OPTICAL) == tail.order(i + 1, tail.OPTICAL)[::-1]
