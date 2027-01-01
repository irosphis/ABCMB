"""Exercise the composite kernel, including rejections, checkpoint recovery and replay."""

from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from dynamics import amplitude_coordinates, coordinates
from foreground import FIXED, linear, priors
from reference.samples import FIXTURE

from . import conditional_step
from .conditional_step import checks
from .direct_hmc import block, column_force
from .measure import digest, save
from .replay_direct import audit
from .run_direct import compile_call
from .run_stream import advance
from .split_hmc import KICK_SCALE, grid_force, split


@pytest.mark.parametrize("mode", ("direct", "split", "separate", "fixed", "frame", "live"))
@pytest.mark.parametrize("pool", [False, True], ids=("first", "pool"))
def test_full_orbit_with_retained_sky(tmp_path, mode, pool, monkeypatch):
    """Analytic conditional with the real bounds, nonlinear transforms and a discrete score."""
    rotating = mode == "live"
    framed = rotating or mode == "frame"
    fixed = mode in ("fixed", "frame")
    blocks = 8 if framed else 2
    direct = rotating or mode == "direct"
    separate = rotating or fixed or mode == "separate"
    names = FIXTURE["names"]
    center, scale = map(np.asarray, (FIXTURE["center"], FIXTURE["scale"]))
    spec = json.loads((Path(__file__).parents[2] / "nuisance.json").read_text())
    encode, decode = amplitude_coordinates(*coordinates(names, center, scale, spec), center, scale)
    n, seed = 4, 32914
    shift = jnp.stack([jnp.full((27,), a) for a in (-0.1, 0.02, 0.07, 0.09)])
    root = jnp.eye(27) * 0.55 + jnp.tril(jnp.ones((27, 27)), -1) * 0.003
    origin = np.linalg.solve(root, -np.asarray(shift).T).T
    _, _, lo, hi = priors(names[FIXED:], spec)
    mean = linear(jnp.asarray(center[FIXED:]))
    std = jnp.asarray(0.55 * scale[FIXED:]).at[1].multiply(jnp.sqrt(center[9] * center[11]))
    chol = jnp.diag(1.0 / std)

    def physical(y):
        return decode(y + shift)

    def sky(x):
        f = (x[:, 2] - center[2]) / scale[2]
        return jnp.zeros((len(x), 4, 2509)).at[:, 0, 2].set(f + 0.1 * jnp.sin(f))

    def joint(x, optical=None):
        c = sky(x)
        slope = (1.0 + 0.1 * jnp.cos((x[:, 2] - center[2]) / scale[2])) / scale[2]
        jac = jnp.zeros((6, *c.shape)).at[2, :, 0, 2].set(slope)
        return c, jac

    def prepare(x, c):
        location = mean[None] + 0.05 * c[:, 0, 2, None] * std[None]
        return location, jnp.broadcast_to(chol, (len(x), 18, 18))

    def score(x, c):
        loc, _ = prepare(x, c)
        high = -0.5 * jnp.sum(((linear(x[:, 9:]) - loc) / std) ** 2, axis=1)
        low = -0.08 * c[:, 0, 2] ** 2
        jump = -1.4 * (c[:, 0, 2] > 0.0)
        prior = -0.5 * jnp.sum(((x[:, :9] - center[:9]) / (scale[:9] * 0.55)) ** 2, axis=1)
        return jnp.stack([high, low, jump, prior], 1)

    def endpoint(q, b):
        x, ld = physical(q @ b.T)[:2]
        c = sky(x)
        return score(x, c), ld, x, c

    def force(q, b):
        parts, ld, x, c = endpoint(q, b)
        return parts.sum(1) + ld, -q, parts, ld, x, c

    candidates = 16
    from score import make_force

    policy = SimpleNamespace(data=tmp_path, foreground=candidates, seed=seed, multiple_try=pool)
    policy.foreground_means = pool and (direct or framed)
    report = {}
    monkeypatch.setattr(conditional_step, "conditional", lambda *_: (prepare, lo, hi, 18))
    update = conditional_step.for_stream(
        policy,
        report,
        names,
        center,
        spec,
        score,
        shift,
        encode,
        decode,
        refresh=make_force(score) if direct else None,
    )
    assert report["retained_columns"] is direct
    assert report["multiple_try"] is pool
    if direct:
        evaluate = column_force(joint, score, physical, retain_columns=True)
        if rotating:
            from .live_rotation import orbit as live_orbit

            sampler = block(
                None, steps=1, count=5, orbit=live_orbit(evaluate, origin), after=update
            )
        else:
            sampler = block(evaluate, steps=2, count=5, after=update)
    elif fixed:
        from .pilot_kicks import fixed_pullback, pilot_response, refreshed, symmetric

        kick = fixed_pullback(physical, score)
        reference = joint(physical(jnp.zeros_like(shift))[0])[1]
        response = pilot_response(reference)

        def evaluate(q, b):
            c = sky(physical(q @ b.T)[0])
            return (*kick(q, b, c, response), c)

        if framed:
            from .round_pipeline import block as rolling

            sampler = rolling(
                5,
                shift,
                jnp.asarray(origin),
                decode,
                score,
                None,
                update,
                response,
                None,
                lambda x, table, *, queue: sky(x),
            )
        else:
            orbit = symmetric(jnp.asarray(origin), evaluate)
            sampler = block(
                None, steps=1, count=5, orbit=orbit, after=refreshed(update, kick, response)
            )
    elif separate:
        from .kick_groups import interleave

        flow = interleave(
            jnp.asarray(origin),
            shift,
            2,
            decode,
            lambda x, context, *, queue: joint(x),
            lambda x, context, *, queue: sky(x),
            score,
            grid_kicks=True,
            separate_foreground=True,
        )

        def orbit(start, dt, steps, metric):
            return flow(start, dt, steps, metric, None, None)

        sampler = block(None, steps=2, count=5, orbit=orbit, after=update)
    else:
        orbit = split(origin, grid_force(force), endpoint)
        sampler = block(None, steps=2, count=5, orbit=orbit, after=update)
    q = jnp.zeros_like(shift)
    parts, ld, x, c = endpoint(q, root)
    lp = parts.sum(1) + ld
    g, jac = (evaluate(q, root)[1], joint(x)[1]) if direct else (q, None)
    if fixed:
        g = evaluate(q, root)[3]
    state = (jax.random.PRNGKey(seed), q, lp, g, parts, c, jnp.asarray(0, jnp.int32))
    if direct:
        state = (*state, jac)
    (tmp_path / "baseline").mkdir()
    (tmp_path / "baseline" / "file").write_bytes(b"toy")
    pilot = tmp_path / "positions"
    pilot.write_bytes(b"fixed")
    template = dict(
        names=names,
        center=center.tolist(),
        scales=scale.tolist(),
        integrator="verlet" if direct else "split",
        **report,
        separate_foreground=separate,
        kick_scale=None if direct or fixed else KICK_SCALE,
        pilot_kicks=fixed,
        pipeline_rounds=framed and fixed,
        start=0.0,
        amplitude=True,
        chains=n,
        completed=0,
        series=[],
        metric_sha256=digest(root),
        origin_sha256=digest(origin),
        block=5,
        blocks=blocks,
        seed=seed,
        dt=0.45,
        steps=1 if fixed or rotating else 2,
    )
    if rotating:
        template.update(integrator="live_rotation", live_band={"fixture": True})
    if fixed:
        template.update(pilot_response_sha256=digest(response), response_points=n)

    def simulate(out, resume=None):
        out.mkdir()
        args = SimpleNamespace(
            out=out,
            data=tmp_path,
            positions=pilot,
            chains=n,
            warm_frame=10 if framed else 0,
            resume_from=resume,
            seed=seed,
            block=5,
            blocks=blocks,
            dt=0.45,
        )
        extra = dict(template=response) if fixed else {}
        if fixed:
            save(out, "columns_00", jac=reference)
        save(out, "initial", z=q, force=g, value=lp, parts=parts, x=x, c=c, ld=ld, **extra)
        save(out, "metric", root=root, shift=shift, origin=origin, pilot_mean=np.zeros(27))
        info = deepcopy(template)
        context = (root, ()) if framed else (root,)
        advance(args, info, state, context, sampler, jax.devices()[0], physical, compile_call)
        if framed:
            assert info["warm_frame"]["rounds"] == 10
            assert not np.array_equal(info["warm_frame"]["factor"], np.eye(9))
        checked = audit(out, np.asarray([[t["start"], 0.0] for t in info["series"]]))
        assert checked["decisions"] == checked["foreground"]["decisions"] == 5 * n * blocks
        assert 0 < checked["acceptances"] < 5 * n * blocks
        assert checked["foreground"]["moved_after_rejection"] > 0
        assert checked["errors"]["conditional_identity"] < 1e-9
        assert info["reverse"]["max_orbit"] < 1e-10
        assert info["reverse"]["lowE_mismatches"] == 0
        if fixed:
            for index in range(blocks):
                with np.load(out / f"block_{index:04d}.npz") as path:
                    assert path["force"].shape == (5, 1, n, 27)
                    forces = jax.jit(jax.vmap(lambda z: evaluate(z, root)[3]))(path["z"])
                    np.testing.assert_allclose(path["fg_force"], forces, rtol=2e-11, atol=2e-11)
        if direct:

            def objective(position):
                components, det, _, _ = endpoint(position, root)
                return jnp.sum(components) + jnp.sum(det)

            oracle = jax.jit(jax.vmap(jax.grad(objective)))
            for index in range(blocks):
                with np.load(out / f"block_{index:04d}.npz") as path:
                    assert "columns" not in path
                    np.testing.assert_allclose(
                        path["fg_force"], oracle(path["z"]), atol=2e-10, rtol=2e-10
                    )
                with np.load(out / f"carry_{index:04d}.npz") as cache:
                    exact = joint(physical(cache["z"] @ root.T)[0])
                    np.testing.assert_allclose(cache["retained_c"], exact[0], atol=1e-11)
                    np.testing.assert_allclose(cache["retained_columns"], exact[1], atol=1e-10)
        return info

    original, again = tmp_path / "original", tmp_path / "again"
    simulate(original)
    assert simulate(again, original)["resumed_blocks"] == blocks - 1
    for name in ("checkpoint", f"block_{blocks - 1:04d}", f"sky_{blocks - 1:04d}"):
        with np.load(original / f"{name}.npz") as old, np.load(again / f"{name}.npz") as new:
            for key in old.files:
                np.testing.assert_array_equal(old[key], new[key])

    with np.load(again / "block_0001.npz") as f:
        damaged = dict(f)
    assert ("fg_pool" in damaged) is pool
    assert ("fg_mean" in damaged) is policy.foreground_means
    if policy.foreground_means:
        assert damaged["fg_mean"].shape == (5, n, 18)
        assert np.isfinite(damaged["fg_mean"]).all()
    damaged["fg_accept"][0, 0] ^= True
    np.savez(again / "block_0001.npz", **damaged)
    with pytest.raises(ValueError, match="Conditional diagnostics"):
        audit(again, np.asarray([[0.0, 0.0]]))


def test_conditional_guard_checks_both_spaces_and_classifies_failures():
    x = jnp.ones((8, 27), jnp.float64)
    parts = jnp.ones((8, 4))
    y = x.at[2, 4].add(1e-15)
    z = x.at[3, 0].add(1e-15)
    decoded = x.at[0, 4].set(jnp.nextafter(1.0, 2.0)).at[4, 3].add(1e-12).at[5, 11].add(1e-8)
    trial = parts.at[6, 1].add(1e-6).at[7, 2].add(0.01)
    valid = jnp.arange(8) != 1
    args = x, z, x, y, decoded, parts, trial
    code, residual = jax.jit(checks)(valid, jnp.eye(27), *args)
    np.testing.assert_array_equal(code, [0, 1, 4, 4, 8, 16, 32, 32])
    assert 0 < float(residual[0, 0]) < 1e-15
    broken = jnp.eye(27).at[0, 12].set(1e-19)
    np.testing.assert_array_equal(checks(valid, broken, *args)[0], code | 2)
