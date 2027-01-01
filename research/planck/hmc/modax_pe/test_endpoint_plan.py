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


@pytest.mark.parametrize("name", ["direct164", "combined164"])
def test_warp_observer_keeps_pair_order_and_all_background_leaves(name):
    from .stream_analysis import validate_split
    from .phase_precision import policy
    from .growth_guard import kernel as descriptor

    def prepare(x):
        return (x[None], x[None, :, 1:2]), ({"a": x[:, 0], "p": (x[:, 2:5],)}, None, None)

    def run(x, t, history):
        n = x.shape[1]
        counter = jnp.broadcast_to(jnp.array([1, 0, 1]), (n, 164, 4, 3))
        stats = jnp.broadcast_to(jnp.array([0, 4, 0, 500]), (n, 164, 4))
        return x[..., 2:5] + t + history["a"][None, :, None] + history["p"][0][None], stats, counter

    data = np.arange(64 * 6, dtype=np.float64).reshape(64, 6)
    with jax.enable_x64(True):
        report = compare(data, prepare, run, run, 500, five=True)
    assert len(report["groups"]) == 2
    assert all(call["changed"] == 0 for group in report["groups"] for call in group)
    plan = EndpointPlan(64, 32)
    plan.validate(common=True, prefetch=True, rolling=True, evolution=name)
    images = [dict(block=32, grid=164, trajectories=5248) for _ in range(3)]
    profile = dict(name=name)
    precision = policy("sss")
    grid = dict(evolution_profile=profile, storage="float32", group_width=32, optical_width=16)
    s = dict(
        chains=64,
        chain_groups=4,
        value_groups=2,
        value_group_size=32,
        pilot_bank={"loaded": True},
        endpoint_sky="ordered-offset-batch",
        pilot_kicks=True,
        pipeline_rounds=True,
        prefetch=True,
        phase_precision="sss",
        external_ode=True,
        kernel=descriptor(),
        common_grid=grid,
        target_options=dict(
            lu="per-regime", precision_by_system=precision, evolution_profile=profile
        ),
        precision_by_system=precision,
        endpoint="modax Rodas5P SSS",
        ode_precision="sss",
        diagnostic_precision=True,
        observer_images=images,
        warp_layout=plan.launch(164, images, five=True),
    )
    validate_split(s)
    with pytest.raises(ValueError, match="optical groups"):
        validate_split(dict(s, common_grid=dict(grid, optical_width=32)))
    with pytest.raises(ValueError, match="grid"):
        validate_split(dict(s, observer_images=[dict(block=32, grid=82, trajectories=2624)] * 3))


@pytest.mark.parametrize("guarded", [True, False])
def test_observer_resource_probe_uses_actual_prefix(monkeypatch, guarded):
    from . import reader
    from .evolution import Options
    from .warp_cost import observer_images

    seen = []

    def resources(config, directions, count, phase, *, physical_sources):
        seen.append((phase, config.window_control))
        assert directions == 0 and physical_sources
        return dict(grid=(count // 32,), block=(32,))

    monkeypatch.setattr(reader, "gpu_resources", resources)
    opts = Options(compact=True, early_system=True, drop_frozen=True, scan_phases=True)
    observer_images(opts, 32 * 164, guarded=guarded)
    assert seen == [(0, guarded), (2, False), (3, False)]
