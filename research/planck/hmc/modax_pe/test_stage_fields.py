"""The last three stages share physical fields but carry separate states."""

import ast

import numpy as np
import pytest

from . import stage_fields, step_limit
from .frozen import layout
from .test_coupling import with_complex_math


@pytest.mark.parametrize("split", [True, False])
@pytest.mark.parametrize("gate", [0, 1])
@pytest.mark.parametrize("k", [1.2e-5, 0.096, 1.1])
def test_endpoint_fields(k, gate, split):
    fields, apply = stage_fields.operators_at_time(split)
    fields = with_complex_math(fields)
    rhs = with_complex_math(layout("early", True, split).rhs)
    rng = np.random.default_rng(240 + gate)
    p = np.array([k, gate, 0.0, 0.08, 0.12, 0.01, 0.02, 0.3, 19.0, 0.9, -0.1])
    u = np.array([5.0, 4.0, -0.3, 0.11, -1.3, 0.005, 0.17, 0.22])
    eps = 1.0e-24
    # Include nonzero frozen moments and their perturbations.
    arg1 = p + 1j * eps * np.r_[np.zeros(3), rng.normal(size=8)]
    arg2 = u + 1j * eps * rng.normal(size=8)
    t = -5.4
    q = (*fields(np.zeros(100), t, arg1, arg2), *arg1[list(stage_fields.PARAMS)])
    assert len(q) == stage_fields.WIDTH
    for _ in range(3):
        y = rng.normal(size=100) + 1j * eps * rng.normal(size=100)
        expected = np.asarray(rhs(y, t, arg1, arg2))
        got = np.asarray(apply(y, t, q))
        np.testing.assert_array_equal(got.real, expected.real)
        np.testing.assert_array_equal(got.imag / eps, expected.imag / eps)


@pytest.mark.parametrize("expr", ["p[5]", "p[11]", "u[25]", "y[idx]", "v[0]"])
def test_unavailable_stage_input(expr):
    with pytest.raises(ValueError):
        stage_fields._Pack().visit(ast.parse(expr, mode="eval").body)


def test_distinct_kernel():
    from modax._generated import plan_system
    from .reader import _specialization
    from .coupling import eligible

    args = (1, True, False, "fp32", True, "early", True)
    shared, opts = _specialization(*args)
    repeated, _ = _specialization(*args, repeat_control=True)
    assert repeated.rhs is not shared.rhs
    assert repeated.rhs._abcmb_repeat is shared.rhs
    assert eligible(plan_system(repeated, 22, opts.spec))


def test_distinct_times():
    times = np.arange(8) / 5.0
    with pytest.raises(ValueError):
        stage_fields.validate(times)
    times[5:] = 1.0
    stage_fields.validate(times)
    times[6] = np.nextafter(1.0, 0.0)
    with pytest.raises(ValueError):
        stage_fields.validate(times)


def test_isolated_build(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="--coupled"):
        step_limit.build(tmp_path / "unsupported", 0.03, stage_fields=True)
    dest = tmp_path / "selected"
    step_limit.build(dest, 0.03, affine=True, coupled=True, stage_fields=True, selected_saves=True)
    file = dest / "modax" / "_generated.py"
    monkeypatch.setattr(step_limit, "source", lambda: file)
    info = step_limit.describe()
    assert info["stage_fields"] == "repeated_time"
    assert info["coupling"] == "early_channels"
    assert info["saves"] == "selection"
    file.write_text(file.read_text() + "\n")
    with pytest.raises(ValueError, match="Unrecognized"):
        step_limit.describe()
