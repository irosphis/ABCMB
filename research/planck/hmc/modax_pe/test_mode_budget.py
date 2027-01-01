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
