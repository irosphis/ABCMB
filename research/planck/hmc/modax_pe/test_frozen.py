"""Algebraic and ABI checks for active variables and carried moment sensitivities."""

import cmath
from types import FunctionType

import numpy as np
import pytest

from .compact import reduced_rhs
from .frozen import layout
from .hierarchy import N, rhs


def complex_math(callback):
    return FunctionType(callback.__code__, {**callback.__globals__, "math": cmath})


@pytest.mark.parametrize(
    "phase, tag, size",
    [
        (0, 0, 100),
        (1, 1, 85),
        (2, 2, 34),
        (3, 3, 7),
        (0, "early", 100),
        (1, "early", 100),
    ],
)
@pytest.mark.parametrize("compact", [False, True])
def test_frozen_rhs_and_coefficients(phase, tag, size, compact):
    # A basis in the original variables checks all active and frozen coefficients.
    # Complex steps also exercise the derivatives of the coefficients and clock.
    rng = np.random.default_rng(89128)
    state = np.eye(N)
    state = state + 1.0e-20j * rng.normal(size=state.shape)
    if compact:
        row = np.array([5.0, 4.0, -0.3, 0.11, -1.3, 0.005, 0.17, 0.22])
        physical = np.array([0.08, 0.12, 0.01, 0.02, 0.3, 19.0])
    else:
        row = rng.normal(size=60)
        physical = np.empty(0)
    u = row + 1.0e-20j * rng.normal(size=row.shape)
    p = (0.17, phase, -0.81) + tuple(physical + 1.0e-20j * rng.normal(size=physical.shape))
    t = -0.5 + 1.0e-20j
    sub = layout(tag, compact)
    assert len(sub.active) == size
    whole = complex_math(reduced_rhs() if compact else rhs)
    reference = np.stack(np.broadcast_arrays(*whole(state, t, p, u)))
    pars = p + tuple(state[list(sub.frozen)])
    compressed = complex_math(sub.rhs)(tuple(state[list(sub.active)]), t, pars, u)
    got = np.zeros_like(reference)
    got[list(sub.active)] = np.stack(np.broadcast_arrays(*compressed))
    np.testing.assert_array_equal(got.real, reference.real)
    np.testing.assert_array_equal(got.imag / 1.0e-20, reference.imag / 1.0e-20)
    # The real part above contains second-order products of imaginary seeds.
    # Test the exact structural zeros on an unperturbed identity matrix.
    plain = tuple(np.real(q) for q in p)
    field = (reduced_rhs() if compact else rhs)(state.real, t.real, plain, u.real)
    a = np.stack(np.broadcast_arrays(*field))
    assert not np.any(a[np.ix_(sub.active, sub.active)][~sub.pattern])


@pytest.mark.parametrize("phase", ["early", 2, 3])
@pytest.mark.parametrize("nd", [0, 4])
@pytest.mark.parametrize("compact", [False, True])
def test_abi(monkeypatch, phase, nd, compact):
    pytest.importorskip("modax")
    import jax
    import jax.numpy as jnp

    from . import reader

    if not jax.config.x64_enabled:
        pytest.skip("Requires JAX_ENABLE_X64=true")
    rng = np.random.default_rng(129)
    cols, batch, modes, saves = nd + 1, 2, 3, 5
    full = jnp.asarray(rng.normal(size=(cols, batch, modes, N)))
    constants = jnp.asarray(rng.normal(size=(cols, batch, 6))) if compact else None
    weights = rng.uniform(0.1, 10.0, size=(batch * modes, N))
    spec = layout(phase, compact)
    keep = reader.READ if nd else reader.KEEP
    steps = np.array([i for i in keep if i in spec.active])
    select = [spec.active.index(i) for i in steps]
    center = np.asarray(full).transpose(2, 1, 0, 3).reshape(modes * batch, cols, N)

    def capture(system, y, times, pars, table, rows, *, settings, **kwargs):
        v = np.asarray(y).reshape(batch * modes, cols, len(spec.active))
        params = np.asarray(pars).reshape(batch * modes, cols, -1)
        np.testing.assert_array_equal(v, center[..., spec.active])
        np.testing.assert_array_equal(params[..., -len(spec.frozen) :], center[..., spec.frozen])
        np.testing.assert_array_equal(rows, np.tile([0, 1], modes))
        np.testing.assert_allclose(
            settings.error_weights,
            weights[:, spec.active] * np.sqrt(len(spec.active) / N),
        )
        if compact:
            np.testing.assert_array_equal(
                params[..., 3:9], np.tile(constants.transpose(1, 0, 2), (modes, 1, 1))
            )
        counters = {
            k: jnp.ones(batch * modes) for k in ("accepted_steps", "rejected_steps", "loop_steps")
        }
        changed = (v + 1.0)[..., select]
        history = jnp.broadcast_to(
            jnp.asarray(changed)[:, None], (batch * modes, saves, cols, len(select))
        )
        return (y + 1.0), history, counters

    monkeypatch.setattr(reader, "_run", capture)
    grid = jnp.zeros((batch, saves, cols, 17 if compact else 121))
    t = jnp.zeros((batch, modes, saves))
    pars = jnp.zeros((batch, modes, 3))
    end, history, _ = reader.segment(
        grid,
        full,
        t,
        pars,
        weights,
        stage_loop=True,
        fused=False,
        lu="fp64",
        tighten=1.0,
        max_steps=2048,
        constants=constants,
        phase=phase,
    )
    assert history.shape[-1] == len(select)
    history = reader.restore_fields(history, full, phase, compact)
    expected = np.asarray(full).copy()
    expected[..., spec.active] += 1.0
    np.testing.assert_array_equal(end, expected)
    np.testing.assert_array_equal(
        history, np.broadcast_to(expected[..., keep][..., None, :], history.shape)
    )


@pytest.mark.parametrize("phase", ["early", 2, 3])
@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("directions, width", [(0, 1), (4, 1), (4, 2), (5, 2)])
def test_delayed_reconstruction(phase, compact, directions, width):
    """The legacy per-copy scatter and delayed gather must agree bit for bit."""
    pytest.importorskip("modax")
    import jax
    import jax.numpy as jnp

    from . import reader
    from .groups import grouped

    cols, batch, modes, saves = directions + 1, 2, 3, 7
    rng = np.random.default_rng(853)
    full = jnp.asarray(rng.normal(size=(cols, batch, modes, N)))
    keep = np.asarray(reader.READ if directions else reader.KEEP)
    active = np.flatnonzero(np.isin(keep, layout(phase, compact).active))
    selected = keep[active]
    weights = np.ones((batch * modes, N))
    times = jnp.asarray(rng.normal(size=(batch, modes, saves)))

    def compare(entry, times):
        def run(early):
            def reader_stub(tab, state, t, p, w, *, constants):
                history = state[..., selected][..., None, :] + t[None, ..., None]
                if early:
                    stable = state[..., keep]
                    out = jnp.broadcast_to(
                        stable[..., None, :], (*stable.shape[:-1], saves, len(keep))
                    )
                    history = out.at[..., active].set(history)
                return (
                    state,
                    history,
                    jnp.zeros((*state.shape[1:3], 3), dtype=jnp.int32),
                )

            _, history, _ = grouped(
                reader_stub,
                jnp.zeros((batch, 2, cols, 1)),
                entry,
                times,
                jnp.zeros((batch, modes, 3)),
                weights,
                constants=None,
                limit=width,
            )
            interior = history[..., 1:-1, :]
            return interior if early else reader.restore_fields(interior, entry, phase, compact)

        return run(True), run(False)

    old, new = jax.jit(compare)(full, times)
    assert old.shape == (cols, batch, modes, saves - 2, len(keep))
    assert np.asarray(old).tobytes() == np.asarray(new).tobytes()


def test_phase_budget():
    from .frozen import system_key, thread_limit
    from .groups import sizes

    keys = [system_key(p, early=True, late=True) for p in range(4)]
    assert keys == ["early", "early", 2, 3]
    assert [sizes(4, thread_limit(k, True, None, 330)) for k in keys] == [
        (2, 2),
        (2, 2),
        (1, 4),
        (1, 4),
    ]
    assert all(sizes(4, thread_limit(k, True, 1, 0)) == (4, 1) for k in keys)
    with pytest.raises(ValueError):
        thread_limit("early", True, 1, 330)
