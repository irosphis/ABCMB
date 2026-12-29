"""The acceptance calculation must retain every angular node and full FP64 support."""

from types import SimpleNamespace

import jax
import numpy as np
import pytest


@pytest.mark.parametrize("variant", ["native", "linear", "paired"])
def test_endpoint_geometry_identity(variant, monkeypatch):
    from . import split_model
    from projection import debye_pair, lens_map
    from projection.options import Projection

    ss, decode, angular, maps = object(), object(), object(), object()
    solver = SimpleNamespace(
        model=SimpleNamespace(SS=ss),
        angular=angular,
        table=(1, 2),
        gpu=jax.devices("cpu")[0],
        projection=Projection(),
    )
    monkeypatch.setattr(lens_map, "build", lambda s: maps)
    monkeypatch.setattr(
        debye_pair, "coefficients", lambda specs, grid: np.array([specs], dtype=np.float64)
    )
    monkeypatch.setattr(split_model, "moving", lambda *a, **kw: (a, kw))
    with jax.enable_x64():
        (pos, kw), (table, context, extra), prec = split_model.endpoint_sky(solver, decode, variant)
    assert pos == (ss, decode, False)
    assert kw["factored"] == (variant != "native")
    assert kw["radial"] == prec.radial
    assert table[:2] == (1, 2) and extra == ()
    if variant == "native":
        assert context is angular
    else:
        assert context == (angular, maps)
    assert prec.support == "full" and prec.angular == "float64" and prec.fraction is None
    if variant == "paired":
        assert prec.radial == "paired64" and table[2].dtype == np.float64
        np.testing.assert_array_equal(table[2], [1])
    else:
        assert len(table) == 2 and prec.radial is None


def test_mixed_endpoint_is_invalid():
    from .split_model import endpoint_sky
    from projection.options import Projection

    with pytest.raises(ValueError, match="full-angle"):
        endpoint_sky(
            SimpleNamespace(projection=Projection("float32", 0.125, "float32")), None, "linear"
        )
    with pytest.raises(ValueError, match="full-angle"):
        endpoint_sky(None, None, "shared")
