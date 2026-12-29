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
from foreground import FIXED, kernel, linear, priors
from reference.samples import FIXTURE

from .conditional_step import bind
from .direct_hmc import block
from .measure import digest, save
from .replay_direct import audit
from .run_direct import compile_call
from .run_stream import advance
from .split_hmc import split


def test_full_split_with_retained_sky(tmp_path):
    """Analytic conditional with the real bounds, nonlinear transforms and a discrete score."""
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
        return jnp.zeros((len(x), 4, 2509)).at[:, 0, 2].set(f)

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
    update = bind(kernel(prepare, lo, hi, score, candidates), seed, shift, encode, decode)
    orbit = split(origin, force, endpoint)
    sampler = block(None, steps=2, count=5, orbit=orbit, after=update)
    q = jnp.zeros_like(shift)
    parts, ld, x, c = endpoint(q, root)
    lp = parts.sum(1) + ld
    state = (jax.random.PRNGKey(seed), q, lp, q, parts, c, jnp.asarray(0, jnp.int32))
    (tmp_path / "baseline").mkdir()
    (tmp_path / "baseline" / "file").write_bytes(b"toy")
    pilot = tmp_path / "positions"
    pilot.write_bytes(b"fixed")
    template = dict(
        names=names,
        center=center.tolist(),
        scales=scale.tolist(),
        integrator="split",
        start=0.0,
        amplitude=True,
        chains=n,
        completed=0,
        series=[],
        foreground=candidates,
        spectra="first orbit per block plus one conditional foreground sky",
        metric_sha256=digest(root),
        origin_sha256=digest(origin),
        block=5,
        blocks=2,
        seed=seed,
        dt=0.45,
        steps=2,
    )

    def simulate(out, resume=None):
        out.mkdir()
        args = SimpleNamespace(
            out=out,
            data=tmp_path,
            positions=pilot,
            resume_from=resume,
            seed=seed,
            block=5,
            blocks=2,
            dt=0.45,
        )
        save(out, "initial", z=q, force=q, value=lp, parts=parts, x=x, c=c, ld=ld)
        save(out, "metric", root=root, shift=shift, origin=origin, pilot_mean=np.zeros(27))
        info = deepcopy(template)
        advance(args, info, state, (root,), sampler, jax.devices()[0], physical, compile_call)
        checked = audit(out, np.asarray([[t["start"], 0.0] for t in info["series"]]))
        assert checked["decisions"] == checked["foreground"]["decisions"] == 40
        assert 0 < checked["acceptances"] < 40
        assert checked["foreground"]["moved_after_rejection"] > 0
        assert checked["errors"]["conditional_identity"] < 1e-9
        assert info["reverse"]["max_orbit"] < 1e-10
        assert info["reverse"]["lowE_mismatches"] == 0
        return info

    original, again = tmp_path / "original", tmp_path / "again"
    simulate(original)
    assert simulate(again, original)["resumed_blocks"] == 1
    for name in ("checkpoint", "block_0001", "sky_0001"):
        with np.load(original / f"{name}.npz") as old, np.load(again / f"{name}.npz") as new:
            for key in old.files:
                np.testing.assert_array_equal(old[key], new[key])

    with np.load(again / "block_0001.npz") as f:
        damaged = dict(f)
    damaged["fg_accept"][0, 0] ^= True
    np.savez(again / "block_0001.npz", **damaged)
    with pytest.raises(ValueError, match="Conditional diagnostics"):
        audit(again, np.asarray([[0.0, 0.0]]))
