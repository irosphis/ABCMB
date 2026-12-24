"""Numerical checks for the research integration of the sparse wavenumber grid."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.interpolate import CubicSpline

from abcmb import model_specs
from abcmb.utils import knodes
from abcmb.utils.batching import equal_chunk, jvp_stage_chunked, xla_safe_chunk
from abcmb.utils.interpolators import cubic_spline
from abcmb.utils.xla_utils import row_major


def test_planck_grid_range_and_cardinality():
    for kind, expected in [("dense", 601), ("sparse", 200)]:
        specs = model_specs.load_specs(dict(l_max=2508, lensing=True, k_grid=kind, k_max=0.5))
        k, _ = model_specs.get_k_axis_perturbations(specs)
        assert len(k) == expected and np.all(np.diff(k) > 0)
        assert k[-1] >= 0.5
        if kind == "sparse":
            n = specs["k_size_cmb"]
            design = knodes.resolve_ksets(specs["ksets"]).fit(specs["k_min"], specs["k_max_cmb"])
            nodes = np.array(k[:n])
            np.testing.assert_allclose(design.nodes(), nodes, rtol=1e-12)
            np.testing.assert_allclose(design.matrix(nodes), np.eye(n), rtol=0, atol=1e-12)
            q = np.asarray(model_specs.get_k_axis_transfer(specs))
            assert q.min() >= nodes.min() and q.max() <= nodes.max()
            np.testing.assert_allclose(design.matrix(q).sum(axis=1), 1.0, rtol=1e-12)
            with pytest.raises(ValueError):
                design.fit(nodes[0], nodes[-1] * 1.01)


def test_interpolated_values_and_directional_derivative():
    knots = np.geomspace(0.15, 12., 23)
    points = np.linspace(knots[0], knots[-1], 103)
    y = np.sin(knots[:, None] * np.arange(1, 6))
    dy = np.cos(knots[:, None] * np.arange(1, 6))
    def evaluate(v):
        return cubic_spline(jnp.array(knots), v, jnp.array(points))

    value, tangent = jax.jvp(evaluate, (jnp.array(y),), (jnp.array(dy),))
    for expected, observed in ((y, value), (dy, tangent)):
        np.testing.assert_allclose(observed, CubicSpline(knots, expected)(points), atol=2.e-12)


def test_batched_layout_with_padding_and_multiple_directions():
    x = jnp.linspace(-1., 1., 7 * 13).reshape(7, 13)
    directions = jnp.linspace(-1., 1., 6 * x.size).reshape(6, *x.shape)
    def evaluate(a):
        return row_major(jnp.sin(a))

    assert equal_chunk(200, 101) == 100
    assert equal_chunk(601, 101) == 101
    chunk = equal_chunk(7, 4)
    result, tangent = jax.jit(
        lambda a, da: jvp_stage_chunked(evaluate, (a,), (da,), chunk)
    )(x, directions)
    np.testing.assert_allclose(result, np.sin(x), atol=1e-14)
    np.testing.assert_allclose(tangent, directions * np.cos(x), atol=1e-14)
    if jax.__version__ == "0.8.1":
        with pytest.warns(UserWarning, match="overflow"):
            assert xla_safe_chunk(8, 2**25) == 3


def test_massive_neutrino_grid_candidates():
    from pathlib import Path

    stage = Path(__file__).parents[1] / "research/planck/hmc/stage"

    def grid(design):
        specs = model_specs.load_specs(dict(l_max=2508, lensing=True, k_grid="sparse",
                                             k_max=0.5, ksets=design))
        k, _ = model_specs.get_k_axis_perturbations(specs)
        return np.asarray(k), np.asarray(model_specs.get_k_axis_transfer(specs))

    k, q = grid(knodes.DEFAULT_DESIGN)
    for name, n in [("shift", 200), ("nested", 234)]:
        trial, transfer = grid(str(stage / f"{name}.json"))
        np.testing.assert_array_equal(transfer, q)
        assert len(trial) == n and np.all(np.diff(trial) > 0)
        np.testing.assert_array_equal(trial[-16:], k[-16:])
        if name == "nested":
            np.testing.assert_allclose(np.min(abs(k[:, None] - trial), axis=1), 0., atol=1.e-15)
        else:
            assert not np.array_equal(k, trial)
