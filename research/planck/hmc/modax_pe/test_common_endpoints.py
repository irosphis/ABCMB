"""Check shared histories, rotating launch order and a signed TE crossing."""

from itertools import permutations

import jax.numpy as jnp
import numpy as np
import pytest

from projection.shared_sky import Reference
from .common_endpoints import cheaper_storage
from .common_report import clocks, spectra


@pytest.mark.parametrize("middle,last", [("common", "storage32"), ("quintic", "weighted")])
def test_paired_clock(middle, last):
    orders = list(permutations(("moving", middle, last)))
    log = {"calls": {}}
    for i, order in enumerate(orders * 2):
        s = dict(ode_s=2.0, trials=300, rejected=50)
        row = dict(s, order=order)
        for name, t in zip(orders[0], (4.0, 2.0, 1.0), strict=True):
            row[name] = dict(s, project_score_s=100.0 if i < 6 else t)
        log["calls"][str(i)] = row
    result = clocks(log)
    assert result[middle]["sky_ratio"] == 2
    assert result[middle]["evolution_plus_sky_ratio"] == 1.5
    assert result[last]["evolution_plus_sky_ratio"] == 2
    log["calls"]["8"][middle]["trials"] += 1
    with pytest.raises(ValueError, match="same evolution"):
        clocks(log)
    log["calls"]["8"][middle]["trials"] -= 1
    log["calls"]["9"]["order"] = orders[0]
    with pytest.raises(ValueError, match="order"):
        clocks(log)


def test_report_zero_te_and_vanishing_bb():
    a = np.ones((2, 3, 4, 2509))
    a[:, :, 0] *= 4.0
    a[:, :, 3, 5] = 0.0
    b = a.copy()
    b[:, :, 3, 5] = 0.002
    metrics = spectra(a, b)
    assert metrics["TE"]["max_fraction"] == pytest.approx(0.001)
    assert metrics["TE"]["max_abs_dl"] == pytest.approx(0.002 * 30 / (2 * np.pi))
    a[:, :, 2, 6] = 0.0
    with pytest.raises(ArithmeticError):
        spectra(a, b)


def test_only_radial_inputs_change_dtype():
    grid = Reference(jnp.arange(8.0), jnp.ones(8), (jnp.ones((8, 3, 8)),))
    table, angular, low = cheaper_storage((grid, 123, 456))
    assert table.chi is grid.chi and table.measure is grid.measure
    assert table.tables[0].dtype == jnp.float32 and grid.tables[0].dtype == jnp.float64
    assert angular == 123 and low == 456
    with pytest.raises(ValueError):
        cheaper_storage((table, None, None))
