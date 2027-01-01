"""Guard the paired controls and scale conventions before running a T4 comparison."""

import numpy as np
import pytest

from .packed_trial import compare, order, summary


def test_compared_outputs():
    shape = (2, 4, 5)
    orig = dict(c=np.ones(shape), parts=np.zeros((2, 4)),
                grad=np.ones((2, 27)), jac=np.ones((6, *shape)))
    new = {key: a.copy() for key, a in orig.items()}
    new["parts"][0, 2] += 0.25
    new["c"][1, 3, 3] += 0.5
    new["jac"][5] *= 2
    new["grad"][0, 4] += 8.0
    out = compare(orig, new, np.arange(1, 28))
    assert out["simall_changes"] == 1
    assert out["sky_max_abs_dl"][3] == pytest.approx(3.0 / np.pi)
    assert out["jacobian_relative"] == [0.0] * 5 + [1.0]
    assert out["force_scaled_max_abs"][4] == 40.0


def test_paired_warm_groups():
    records = {}
    for i in range(6):
        standard = [0.25, 0.25] if i > 1 else [100.0, 0.5]
        records[str(i)] = dict(
            order=order(i), evolution_s=1.0,
            timings_s=dict(standard=standard, packed=[0.15, 0.25]),
            checks=dict(jacobian_relative=[0.0] * 6, cosmology_relative=0.0, simall_changes=0),
        )
    r = summary(records)
    assert r["ratio_of_means"] == pytest.approx(1.25)
    assert r["ode_plus_projection_ratio"] == pytest.approx(1.25 / 1.20)
    records["3"]["order"] = order(2)
    with pytest.raises(ValueError, match="paired"):
        summary(records)
