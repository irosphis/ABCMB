"""Physical response checks at the CPU buffer and GPU scan boundaries."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from . import live_band, band_force
from .band_force_parts import attribute


def test_clock_signature():
    from .thermal_clock import FRACTION_BITS

    h = live_band.chemistry_record("hydrogen")
    assert h == dict(helium="kvaerno3", hydrogen="rodas5p", dense="parallel")
    assert live_band.chemistry_record("binary") == dict(h, step_fraction_bits=FRACTION_BITS)
    with pytest.raises(ValueError, match="clock"):
        live_band.chemistry_record("all")


def test_projection_dispatch(monkeypatch):
    from projection import compact_response
    from . import source_response

    assert live_band.response_operator(None, None, None, None, "standard") == "standard"
    with pytest.raises(ValueError, match="optics"):
        live_band.response_operator("unknown", None, None, None, None)
    model = SimpleNamespace(SS="angular")
    monkeypatch.setattr(
        compact_response, "operator", lambda ss, info, packed: (ss, info, packed)
    )
    monkeypatch.setattr(live_band.pipeline, "projection", lambda *args: args)
    monkeypatch.setattr(source_response, "projection", lambda *args: args)
    for method, reader in (("packed", "decode"), ("sources", model)):
        chosen = live_band.response_operator(method, model, "nodes", "decode", None)
        assert chosen == (reader, ("angular", "nodes", True), 8)


def test_profile_is_opt_in():
    config = SimpleNamespace(
        chains=8,
        ode_precision="single",
        host_workers=2,
        wave_tiles=1,
        early_system=True,
        merge_saves=True,
        atomic_rates=True,
        column_pullback=True,
        endpoint_sky="native",
        primary_spline=None,
        angular_response=False,
    )
    live_band.check(config)
    live_band.check(SimpleNamespace(**(vars(config) | {"chains": 16, "passive_tau": "measure"})))
    live_band.check(SimpleNamespace(**(vars(config) | {"passive_tau": "apply"})))
    for key, value in [
        ("passive_tau", "measure"),
        ("chains", 4),
        ("ode_precision", "double"),
        ("wave_tiles", 2),
        ("column_pullback", False),
        ("primary_spline", "weighted"),
    ]:
        with pytest.raises(ValueError):
            live_band.check(SimpleNamespace(**(vars(config) | {key: value})))


def test_physical_cpu_pairs_in_a_real_scan():
    rows = np.arange(48, dtype=np.float64).reshape(8, 6)

    def native(x, dual):
        assert dual
        return x, jnp.tile(x, (4, 1, 1)), jnp.tile(x, (6, 1, 1))

    def encode(x, dx):
        return jnp.concatenate((x[None], dx))

    cpu, prep, _ = band_force.prepare_background(native, encode, rows)
    call = live_band.callback(cpu, rows)

    def step(state, i):
        physical, bg = prep(call(state))
        return bg[0] + i, physical

    @jax.jit
    def run(x):
        return jax.lax.scan(step, x, jnp.arange(4))

    last, outputs = run(rows)
    np.testing.assert_array_equal(last, rows + 6)
    np.testing.assert_array_equal(outputs[:, 0], rows[None] + np.array([0, 0, 1, 3])[:, None, None])


def test_reject_out_of_range_or_invalid_histories():
    sky = jnp.zeros((8, 4, 2509), dtype=jnp.float64)
    jac = jnp.zeros((6, *sky.shape), dtype=jnp.float64)
    flags = jnp.broadcast_to(jnp.array([0, 400, 19, 500]), (8, 164, 4))
    ratio = jnp.ones(8)
    check = jax.jit(live_band.checked)
    c, g = check(sky, jac, flags, ratio, 0.06)
    assert bool(jnp.isfinite(c).all() & jnp.isfinite(g).all())
    flags = flags.at[1, 3, 0].set(1).at[2, 1, 3].set(499)
    ratio = ratio.at[3].set(1.065)
    jac = jac.at[5, 4, 1, 100].set(jnp.inf)
    c, g = check(sky, jac, flags, ratio, 0.06)
    wanted = [True, False, False, False, False, True, True, True]
    np.testing.assert_array_equal(np.isfinite(c).all((1, 2)), wanted)
    np.testing.assert_array_equal(np.isfinite(g).all((0, 2, 3)), wanted)


def test_symmetric_force_attribution():
    rng = np.random.default_rng(722)

    def sample():
        return (
            rng.normal(size=(5, 6)),
            rng.normal(size=(6, 5, 4, 22)),
            rng.normal(size=(5, 4, 22)),
        )

    a, b = sample(), sample()
    scale = np.geomspace(0.01, 0.2, 6)
    diff, sky, columns = attribute(a, b, scale)
    np.testing.assert_allclose(diff, sky + columns)
    np.testing.assert_allclose(np.stack(attribute(b, a, scale)), -np.stack([diff, sky, columns]))
    np.testing.assert_array_equal(attribute(a, (a[0], b[1], a[2]), scale)[1], 0.0)
    np.testing.assert_array_equal(attribute(a, (b[0], a[1], b[2]), scale)[2], 0.0)


@pytest.mark.parametrize("groups", [2, 4])
def test_physical_groups_queue_per_drift(groups):
    from .chain_groups import Ahead, compare_schedule, live_work

    x = np.arange(8 * groups * 6, dtype=np.float64).reshape(8 * groups, 6)
    with Ahead() as worker:

        def cpu(rows):
            return (np.asarray(rows) ** 2,)

        host = live_band.callback(cpu, x[:8], ahead=worker)

        def evaluate(y):
            def device(rows, buffers):
                sky = (buffers[0] + rows)[:, None, :]
                return sky, jnp.arange(6.0)[:, None, None, None] * sky

            return live_band.grouped(y, host, device, 8, prefetch=True)

        fn = jax.jit(evaluate)
        c, j = fn(x)
        np.testing.assert_array_equal(c[:, 0], x * x + x)
        np.testing.assert_array_equal(j, np.arange(6.0)[:, None, None, None] * np.asarray(c))
        pilot = compare_schedule(worker, fn, [x + i for i in range(4)])
        worker.configure(True)
        start = worker.totals()

        @jax.jit
        def run(z):
            def advance(r, i):
                sky, jac = evaluate(r)
                return r + i, (sky, jac)

            return jax.lax.scan(advance, z, jnp.ones(6))

        _, (sky, jac) = jax.block_until_ready(run(x))
        expected = x[None] + np.arange(6)[:, None, None]
        np.testing.assert_array_equal(sky[:, :, 0], expected**2 + expected)
        np.testing.assert_array_equal(jac[:, 1], sky)
        stats = {k: v - start[k] for k, v in worker.totals().items()}
        assert stats["queued"] == 6 * (groups - 1) and worker.pending is None
        report = dict(
            live_band=True,
            host_counters=worker.counters,
            chains=groups * 8,
            group_size=8,
            chain_groups=groups,
            block=2,
            steps=3,
            completed=2,
            prefetch_check=pilot,
            prefetch=pilot["used"],
            resumed_blocks=1,
            series=[dict(host=[stats])],
        )
        assert live_work(report)["force"]["calls"] == 6 * groups
        report["drift_queue"] = True
        with pytest.raises(ValueError):
            live_work(report)
        stats["queued"] += 4
        stats["crossing"] = 4
        assert live_work(report)["force"]["queued"] == 6 * groups - 2
        stats["queued"] -= 1
        with pytest.raises(ValueError):
            live_work(report)


def test_reject_implicit_host_serialization():
    rows = jnp.ones((16, 6))
    with pytest.raises(ValueError):
        live_band.grouped(rows, None, None, 8, prefetch=False)
    with pytest.raises(ValueError):
        live_band.grouped(rows[:6], None, None, 8, prefetch=True)


def test_differing_bits_identifies_signed_zero():
    from .save_cost import differing_bits

    x = jnp.zeros((5, 2, 3, 4, 5), jnp.float64)
    y = x.at[1, 0, 0, 0, 0].set(-0.0)
    y = y.at[3, 1, 0, 0, :].set(0.1)
    np.testing.assert_array_equal(differing_bits(x, y), [0, 1, 0, 5, 0])


def test_passive_signature_tracks_integrator():
    from dataclasses import asdict

    kernel = dict(
        max_step=0.03,
        saves="selection",
        ordering="probe",
        ceiling_scope="probe",
        stage_storage="probe",
    )
    baseline = band_force.options(kernel)
    active = band_force.options(kernel, passive_tau=True)
    assert not baseline.passive_tau and active.passive_tau
    assert asdict(active) == {**asdict(baseline), "passive_tau": True}
    import json
    from .stream_analysis import live_options_match

    original = json.loads(json.dumps(asdict(baseline)))
    assert live_options_match(original, baseline)
    assert original.pop("horizon") is None
    assert live_options_match(original, baseline)
    assert not live_options_match(original, active)
    assert not live_options_match(dict(original, horizon="short"), baseline)
    assert not live_options_match(dict(original, extra=None), baseline)
