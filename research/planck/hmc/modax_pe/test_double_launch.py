"""Check both sides of the FP64 modax call without allocating a GPU."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from . import double_image, double_launch

pytest.importorskip("modax")


def build_record():
    return dict(
        precision="double",
        compiler_target=[7, 5],
        kernel={"source_sha256": double_launch.TARGET},
        images=[
            dict(
                phase=phase,
                block=32,
                entry="kernel",
                input_kinds=list(double_launch.kinds()),
                **double_image.dimensions(phase),
            )
            for phase in double_image.PHASES
        ],
    )


def test_signature_and_precision_gate():
    record = build_record()
    double_launch.check_images(record, (7, 5))
    with pytest.raises(RuntimeError, match="Incompatible"):
        double_launch.check_images(record, (8, 0))
    record["images"][1]["input_kinds"][3] = 4
    with pytest.raises(RuntimeError, match="declaration"):
        double_launch.check_images(record, (7, 5))
    record = build_record()
    record["images"][2]["outputs"].pop()
    with pytest.raises(RuntimeError, match="declaration"):
        double_launch.check_images(record, (7, 5))
    record = build_record()
    record["precision"] = "single"
    with pytest.raises(RuntimeError, match="Incompatible"):
        double_launch.check_images(record, (7, 5))


@pytest.mark.parametrize("phase", double_image.PHASES)
def test_every_operand_matches_the_native_double_launch(monkeypatch, phase):
    from modax import _jax_common as common
    from modax import _jax_numba_custom_call as ffi
    from modax._solve import SolveSettings

    spec = double_image.dimensions(phase)
    n = spec["n"]
    rng = np.random.default_rng(n)
    count, nt, nb = 10, 23, 2
    y = rng.normal(size=(count, n))
    times = np.sort(rng.normal(size=(count, nt)), axis=1)
    params = rng.normal(size=(count, spec["params"]))
    table = rng.normal(size=(nb, 41, 17))
    rows = np.arange(count, dtype=np.int32) % nb
    settings = SolveSettings(1.0e-4, 1.0e-6, 0.01, 2048, rng.uniform(size=(count, n)))
    hook_size = nt * len(spec["outputs"])
    captured = []

    def fake(launch, inputs, specs, **kw):
        captured.append((inputs, specs, kw))
        return tuple(jnp.arange(np.prod(s.shape), dtype=s.dtype).reshape(s.shape) for s in specs)

    monkeypatch.setattr(common, "ffi_abi_call", fake)
    monkeypatch.setattr(ffi, "ffi_abi_call", fake)
    with jax.enable_x64():
        native = common.prepare_inputs(y, times, params, settings, None, table, rows)
        state, a, r, l, h = common.ensemble_ffi_call(
            None, native, settings, n_save_hist=1, hook_size=hook_size
        )
        end, out, stats = double_launch.bind(None, phase, y, times, params, table, rows, settings)
        np.testing.assert_array_equal(state, end)
        np.testing.assert_array_equal(h, out.reshape(count, hook_size))
        assert out.shape == (count, nt, 1, len(spec["outputs"]))
        for x, k in zip((a, r, l), ("accepted_steps", "rejected_steps", "loop_steps"), strict=True):
            np.testing.assert_array_equal(x, stats[k])
        left, right = captured
        assert left[1:] == right[1:]
        for i, j in zip(left[0], right[0], strict=True):
            assert i.dtype == j.dtype
            np.testing.assert_array_equal(i, j)
        with pytest.raises(ValueError, match="FP64"):
            double_launch.bind(None, phase, y.astype("f4"), times, params, table, rows, settings)
        with pytest.raises(ValueError, match="FP64"):
            double_launch.bind(None, phase, y, times, params, table[:, :, :16], rows, settings)


def test_corrupt_image_is_rejected_before_loading(tmp_path):
    path = tmp_path / "early.cubin"
    path.write_bytes(b"invalid")
    image = dict(size_bytes=path.stat().st_size, sha256="unknown")
    with pytest.raises(ValueError, match="Incomplete"):
        double_launch.load_function(None, image, path)


def test_accepted_value_comparison_keeps_points_and_order(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from research.planck.hmc.operator.device import binding
    from . import split_model, value_cost

    def sample(y):
        return (y,), None

    def endpoint(y, k):
        return y, jnp.tile(jnp.array([0, 1, 0, 500]), (len(y), 1, 1))

    def sky(h, times, bg, values):
        return h[:, None, :], None

    def score(y, c):
        return c[:, 0, :4]

    monkeypatch.setattr(binding, "make_call", lambda *a, **kw: endpoint)
    monkeypatch.setattr(split_model, "moving", lambda *a, **kw: sky)
    data = jnp.arange(1, 8 * 27 + 1, dtype=jnp.float64).reshape(8, 27)
    pe = SimpleNamespace(k_axis_perturbations=jnp.ones(1))
    solver = SimpleNamespace(model=SimpleNamespace(PE=pe, SS=None), evolution=None, samples=500)
    options = SimpleNamespace(out=tmp_path, chain_groups=4, endpoint_sky="paired")
    from projection import debye_pair

    log = {}
    values = jnp.zeros((2, debye_pair.KNOTS, 2), dtype=jnp.float64)
    value_cost.compare(
        data, score, options, log, solver, None, sample, endpoint, sky, ((1, 2, values), (), ())
    )
    runs = log["value_check"]["runs"]
    assert len(runs) == 4
    for i, record in enumerate(runs):
        assert record["relative_l2"] == 0.0
        assert record["order"][i % 2] == "cuda"
        for tag in ("cuda_linear", "modax_linear", "modax_paired", "modax_packed"):
            with np.load(tmp_path / f"value_{tag}_{i:02d}.npz", allow_pickle=False) as saved:
                np.testing.assert_array_equal(saved["rows"], data[2 * i : 2 * i + 2])
                np.testing.assert_array_equal(saved["parts"], data[2 * i : 2 * i + 2, :4])


@pytest.mark.parametrize("failure", [True, False])
def test_context_released_on_exit(monkeypatch, failure):
    from types import SimpleNamespace

    calls = []

    class Driver:
        def __getattr__(self, name):
            def run(*args):
                calls.append(name)
                if "Primary" in name:
                    assert args[-1] == 2
                return 0

            return run

    driver = Driver()
    monkeypatch.setattr(jax, "local_devices", lambda **kw: [SimpleNamespace(local_hardware_id=2)])
    monkeypatch.setattr(double_launch.ctypes, "CDLL", lambda _: driver)
    try:
        with double_launch.primary() as actual:
            assert actual is driver
            if failure:
                raise KeyError("bad image")
    except KeyError:
        assert failure
    assert calls == [
        "cuDevicePrimaryCtxRetain",
        "cuCtxPushCurrent_v2",
        "cuCtxPopCurrent_v2",
        "cuDevicePrimaryCtxRelease_v2",
    ]


def test_two_calls_keep_full_wavenumber_and_chain_order():
    from .value_cost import two_calls

    def narrow(x, y):
        assert x.shape == (1, 4, 7, 3)
        h = x + y[..., None]
        status = jnp.stack((x[0, ..., 0], y[0]), axis=-1)
        return h, status, None

    x = jnp.arange(1 * 8 * 7 * 3).reshape(1, 8, 7, 3)
    y = jnp.arange(1 * 8 * 7).reshape(1, 8, 7)
    history, counts = jax.jit(two_calls(narrow))(x, y, jnp.ones(7))
    np.testing.assert_array_equal(history, x + y[..., None])
    np.testing.assert_array_equal(counts[..., 0], x[0, ..., 0])
    np.testing.assert_array_equal(counts[..., 1], y[0])
