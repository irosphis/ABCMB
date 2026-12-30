"""Verify the grouping, ABI checks and exact reuse of the input cosmologies."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from .endpoint_plan import EndpointPlan
from .warp_cost import compare, padded, verify


@pytest.mark.parametrize("chains,rows", [(16, 8), (32, 8), (32, 16), (32, 32), (64, 16), (64, 32)])
def test_geometry(chains, rows):
    plan = EndpointPlan(chains, rows)
    assert EndpointPlan.from_groups(chains, plan.groups) == plan
    assert plan.batches * rows == chains
    plan.validate(rolling=plan.batches == 2, prefetch=plan.batches > 1, common=False)
    with pytest.raises(ValueError, match="Prefetch"):
        plan.validate(rolling=False, prefetch=plan.batches == 1, common=False)


def test_invalid_geometry():
    for pair in [(16, 32), (64, 8), (48, 16), (64, 11)]:
        with pytest.raises(ValueError):
            EndpointPlan(*pair)
    with pytest.raises(ValueError):
        EndpointPlan.from_groups(32, 3)
    with pytest.raises(ValueError, match="Rolling"):
        EndpointPlan(64, 16).validate(rolling=True, prefetch=True, common=False)
    plan = EndpointPlan(64, 32)
    with pytest.raises(ValueError, match="moving"):
        plan.validate(rolling=True, prefetch=True, common=True)
    records = [dict(block=32, grid=200, trajectories=6400) for _ in range(3)]
    assert plan.launch(200, records)["modes_per_warp"] == 1
    records[2]["grid"] = 100
    with pytest.raises(ValueError):
        plan.launch(200, records)


def test_per_wave_imbalance():
    work = np.zeros((32, 4, 4, 3), dtype=int)
    work[:, :, :, 2] = np.asarray([20, 30, 1, 50])[None, :, None]
    np.testing.assert_array_equal(padded(work, 16), np.full(4, 64 * (30 + 50)))
    np.testing.assert_array_equal(padded(work, 32), np.full(4, 32 * 101))
    work[:16] *= 2
    np.testing.assert_array_equal(padded(work, 16), np.full(4, 32 * 3 * (30 + 50)))
    np.testing.assert_array_equal(padded(work, 32), np.full(4, 64 * 101))
    with pytest.raises(ArithmeticError):
        verify(np.zeros((32, 4, 4), dtype=int), work, 500)


def test_prepared_once_and_history_order():
    calls = []

    def prepare(x):
        calls.append(x.copy())
        return (x[None], x[None, :, :1]), ()

    def kernel(x, y):
        n = x.shape[1]
        counter = jnp.broadcast_to(jnp.array([1, 0, 1]), (n, 4, 4, 3))
        stats = jnp.broadcast_to(jnp.array([0, 4, 0, 500]), (n, 4, 4))
        return x + y, stats, counter

    x = np.arange(64 * 6, dtype=np.float64).reshape(-1, 6)
    with jax.enable_x64(True):
        scores = compare(x, prepare, kernel, kernel, 500)
    np.testing.assert_array_equal(np.concatenate(calls), x)
    assert len(scores["groups"]) == 2
    for group in scores["groups"]:
        assert len(group) == 4
        assert all(z["changed"] == z["changed_intervals"] == z["changed_modes"] == 0 for z in group)
        assert all(z["slots16"] == z["slots32"] == z["attempts"] for z in group)


def test_saved_layout():
    from .stream_analysis import validate_split

    images = [dict(block=32, grid=200, trajectories=6400) for _ in range(3)]
    s = dict(
        chains=64,
        chain_groups=4,
        value_groups=2,
        value_group_size=32,
        pilot_bank={"replayed": True},
        pilot_kicks=True,
        pipeline_rounds=True,
        prefetch=True,
        target_options={"lu": "fp64"},
        double_build={"images": images, "precision": "double"},
        warp_layout=EndpointPlan(64, 32).launch(200, images),
        endpoint="modax Rodas5P FP64",
        diagnostic_precision=False,
        ode_precision="double",
    )
    validate_split(s)
    del s["warp_layout"]
    with pytest.raises(ValueError, match="layout"):
        validate_split(s)
