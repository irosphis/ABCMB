"""Check direction order, callback count boundaries and chain independence."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from .bridge import spectrum
from .stream import chunks, pack, paired_background


def test_full_angle_inputs_keep_one_discretization(monkeypatch):
    from types import SimpleNamespace
    from projection import debye_pair, lens_map
    from projection.options import Projection
    from .stream import FULL_SKIES, PAIRED_SKIES, angle_method, full_inputs
    from .endpoint_plan import SPLINE_SKIES, BATCH_SKIES

    assert set(SPLINE_SKIES) <= set(FULL_SKIES) | set(BATCH_SKIES)
    assert set(BATCH_SKIES).isdisjoint(FULL_SKIES)

    solver = SimpleNamespace(
        model=SimpleNamespace(SS=object()),
        gpu=jax.devices()[0],
        table=(jnp.ones(2), jnp.zeros(2)),
        angular=object(),
        projection=Projection(),
    )
    monopoles = object()
    monkeypatch.setattr(lens_map, "build", lambda ss, compact=False: (monopoles, compact))
    monkeypatch.setattr(debye_pair, "coefficients", lambda spec, grid: spec + 2)
    monkeypatch.setattr(debye_pair, "pack", lambda values, grid: values + 4)
    for variant in FULL_SKIES:
        t, a, mode = full_inputs(solver, variant)
        assert all(v is ref for v, ref in zip(t[:2], solver.table, strict=True))
        assert mode.fraction is None and mode.angular == "float64" and mode.support == "full"
        if variant == "native":
            assert a is solver.angular
        else:
            assert a == (
                solver.angular,
                (monopoles, angle_method(variant) in ("sweep", "combined", "grouped", "offset")),
            )
        radial, _, angle = variant.partition("-")
        assert angle_method(variant) == (angle or None)
        if radial in PAIRED_SKIES:
            assert mode.radial == radial + "64" and len(t) == 3
            np.testing.assert_array_equal(t[-1], [3, 3] if variant == "paired" else [7, 7])
        else:
            assert mode.radial is None and len(t) == 2
    with pytest.raises(ValueError):
        full_inputs(solver, "shared")
    solver.projection = Projection(fraction=0.125)
    with pytest.raises(ValueError):
        full_inputs(solver, "linear")


def toy(background):
    def encode(z, dz):
        return (jnp.concatenate((z[None], dz), axis=0), jnp.ones((5, 2, 3)))

    def evolve(y, times):
        assert y.shape[1] == 8 and times.shape == (5, 8, 3)
        status = jnp.zeros((8, 2, 4), jnp.int32).at[..., 3].set(3)
        status = status.at[:, 0, 0].set((y[0, :, 0] < 0).astype(jnp.int32))
        return jnp.broadcast_to(y[:, :, :2, None, None], (5, 8, 2, 3, 1)), status, None

    def decode(h, t, z, dz):
        assert h.shape[1] == 2
        assert z.shape == (2, 4) and dz.shape == (4, 2, 4)
        return h[0, :, :, 0, 0], h[1:, :, :, 0, 0]

    def project(table, z, dz, dp, pt, dpt, angular):
        sky = pt + table * z[:, 2:] + angular * dp[:2].T
        columns = jnp.pad(dpt + table * dz[:, :, 2:], ((0, 2), (0, 0), (0, 0)))
        columns = columns.at[4, :, 0].set(angular).at[5, :, 1].set(angular)
        return sky[:, None, :], columns[:, :, None, :]

    return chunks(background, encode, evolve, decode, project, 3)


def native(q, diff):
    assert diff and q.shape == (2, 6)
    return jnp.sin(q[:, :4]), jnp.eye(4)[:, None, :] * jnp.cos(q[None, :, :4]), q[:, 4:].T


@pytest.mark.parametrize("independent", [False, True])
def test_several_chains_preserve_jvp_and_vjp(independent):
    if independent:
        pytest.importorskip("modax")
    x = jnp.arange(1, 49, dtype=jnp.float64).reshape(8, 6) / 72
    producer, report = paired_background(native, x)
    assert report["leaves"] == 3 and report["buffers"] == 1
    joint = toy(producer)
    fn = spectrum(lambda q: joint(q, 0.6, 0.3), independent)

    def direct(q):
        c = jnp.sin(q[:, :2]) + 0.6 * jnp.sin(q[:, 2:4]) + 0.3 * q[:, 4:]
        return c[:, None, :]

    weights = x[:, :2, None].transpose(0, 2, 1)
    for f in (
        lambda g: jax.jit(g)(x),
        lambda g: jax.jit(jax.grad(lambda y: (g(y) * weights).sum()))(x),
    ):
        np.testing.assert_allclose(f(fn), f(direct), rtol=2e-12, atol=2e-12)
    y = x.at[5, 0].set(-0.3)
    c, columns = jax.jit(joint)(y, 0.6, 0.3)
    assert np.isnan(c[5]).all() and np.isnan(columns[:, 5]).all()
    assert np.isfinite(c).all((1, 2)).sum() == 7
    assert np.isfinite(columns).all((0, 2, 3)).sum() == 7


def test_reject_dropped_row():
    with pytest.raises(ValueError):
        paired_background(native, jnp.ones((7, 6)))
    with pytest.raises(ValueError):
        pack(jnp.zeros((4, 6, 3, 2)))


def test_limit_curvature_only_shrinks_stiff_directions():
    from .pilot_metric import limit_curvature

    def decode(x):
        return x, jnp.zeros(len(x)), None, None

    def score(x, c):
        return jnp.zeros((len(x), 4)).at[:, 0].set(-0.5 * jnp.sum(x * x, axis=1))

    root = np.diag([0.1, 0.4, 0.5, 1.0, 1.5, 4.0])
    q = jnp.zeros((3, 6))
    sky = jnp.zeros((3, 4, 3))
    cols = jnp.zeros((6, *sky.shape))
    out, meta = limit_curvature(q, root, sky, cols, decode, score)
    np.testing.assert_allclose(out, np.minimum(1, root), atol=1e-12)
    np.testing.assert_allclose(meta["max_eigenvalue_after"], 1.0, atol=1e-12)
    with pytest.raises(ValueError):
        limit_curvature(q, root, sky, cols, decode, score, eps=0)


@pytest.mark.parametrize("column_pullback", [False, True])
def test_direct_disk_replay_with_thinned_sky_only(tmp_path, column_pullback):
    """The fixture exercises the HMC and storage code with a small analytic sky."""
    import json
    from pathlib import Path
    from types import SimpleNamespace

    pytest.importorskip("modax")
    from dynamics import amplitude_coordinates, coordinates
    from reference.samples import FIXTURE
    from score import make_force, pullback

    from .measure import digest, save
    from .replay_direct import audit
    from .run_direct import compile_call
    from .run_stream import sample

    import shutil
    import time
    from copy import deepcopy

    (tmp_path / "baseline").mkdir()
    (tmp_path / "baseline" / "toy").write_bytes(b"discrete")
    positions = tmp_path / "positions"
    positions.write_bytes(b"pilot")
    args = SimpleNamespace(
        out=tmp_path,
        steps=2,
        block=2,
        blocks=2,
        dt=0.22,
        seed=41,
        warm=1,
        data=tmp_path,
        positions=positions,
        resume_from=None,
        column_pullback=column_pullback,
    )
    info = dict(
        names=FIXTURE["names"],
        center=FIXTURE["center"],
        scales=FIXTURE["scale"],
        chains=2,
        series=[],
        completed=0,
        amplitude=True,
        spectra="first orbit per block",
    )
    info.update({k: getattr(args, k) for k in ("steps", "block", "blocks", "dt", "seed")})
    spec = json.loads((Path(__file__).parents[2] / "nuisance.json").read_text())
    center, scale = np.array(info["center"]), np.array(info["scales"])
    encode, decode = amplitude_coordinates(
        *coordinates(info["names"], center, scale, spec), center, scale
    )
    shift = jnp.asarray(encode(np.asarray(FIXTURE["seed_x"])))
    root = 0.4 * np.eye(len(center))
    info["metric_sha256"] = digest(root)
    info["start"] = time.time()
    template = deepcopy(info)
    save(tmp_path, "metric", root=root, shift=shift)
    x = decode(shift)[0]

    def joint(u):
        c = jnp.zeros((len(u), 4, 2509)).at[:, 1, 2].set(u[:, 3])
        t = jnp.zeros((6, *c.shape)).at[3, :, 1, 2].set(1.0)
        return c, t

    def score(y, c):
        q = -0.5 * jnp.sum(((y - center) / scale) ** 2, axis=1)
        return jnp.stack(
            (q, -(c[:, 1, 2] ** 2), jnp.floor(c[:, 1, 2] * 40.0) / 10.0, q * 0.1), axis=-1
        )

    c, jac = joint(x[:, :6])
    terms, gx, gc = make_force(score)(x, c)
    sample(
        args,
        info,
        jax.devices()[0],
        joint,
        (),
        shift,
        decode,
        score,
        None,
        root,
        (terms, pullback(gx, gc, jac)),
        compile_call,
    )
    times = np.array([[v["start"], 2.0] for v in info["series"]])
    result = audit(tmp_path, times)
    assert result["decisions"] == 8
    assert info["reverse"]["max_momentum"] < 1e-9
    assert info["reverse"]["max_orbit"] < 1e-9
    assert (tmp_path / "backward_sky.npz").exists()
    # A client can lose the device after the last forward block but before
    # saving the reverse audit. Regenerate that block in a fresh directory.
    old = tmp_path / "interrupted" / "stream"
    old.mkdir(parents=True)
    for p in tmp_path.iterdir():
        if p.suffix in (".json", ".npz"):
            shutil.copyfile(p, old / p.name)
    (old.parent / "gpu_samples.csv").write_text("header\n")
    new = tmp_path / "fresh"
    new.mkdir()
    args.out, args.resume_from = new, old
    save(new, "metric", root=root, shift=shift)
    restarted = deepcopy(template)
    sample(
        args,
        restarted,
        jax.devices()[0],
        joint,
        (),
        shift,
        decode,
        score,
        None,
        root,
        (terms, pullback(gx, gc, jac)),
        compile_call,
    )
    assert restarted["resumed_blocks"] == 1
    assert restarted["completed"] == info["completed"]
    assert audit(new, times)["decisions"] == result["decisions"]
    for name in ("block_0000", "block_0001", "sky_0001", "checkpoint", "reverse"):
        with np.load(new / (name + ".npz")) as got, np.load(tmp_path / (name + ".npz")) as ref:
            for k in ref:
                np.testing.assert_array_equal(got[k], ref[k])
    from .continuation import recover

    with np.load(tmp_path / "carry_0000.npz") as c:
        example = tuple(c[v] for v in ("key", "z", "value", "force", "parts"))
    args.dt *= 2
    with pytest.raises(ValueError, match="Different physical"):
        recover(args, template, example, jax.devices()[0])
    args.dt /= 2
    with (old / "block_0000.npz").open("ab") as f:
        f.write(b"bad data")
    with pytest.raises(ValueError, match="recorded digest"):
        recover(args, template, example, jax.devices()[0])
    with np.load(tmp_path / "block_0000.npz", allow_pickle=False) as f:
        assert "c" not in f and f["trial"].shape == (2, 2, 2, 27)
    with np.load(tmp_path / "sky_0000.npz", allow_pickle=False) as f:
        table = dict(f)
    table["parts"][0, 0, 1] += 1
    save(tmp_path, "sky_0000", **table)
    with pytest.raises(AssertionError):
        audit(tmp_path, times)
