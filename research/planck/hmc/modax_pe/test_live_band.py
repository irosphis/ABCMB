"""Physical response checks at the CPU buffer and GPU scan boundaries."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from . import live_band, band_force
from .band_force_parts import attribute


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
    for key, value in [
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
