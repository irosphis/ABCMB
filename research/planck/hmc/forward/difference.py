"""End-to-end symmetric differences at several scales, separating discrete lowE."""

import argparse
import json
from pathlib import Path

import numpy as np

from common import save

STEPS = (0.4, 0.12, 0.04)
HERE = Path(__file__).resolve().parent


def generate(out, compute):
    cfg = json.loads((HERE.parent/"stage/points.json").read_text())
    seed = np.asarray(cfg["seed_x"])[0]
    scale = np.asarray(cfg["scale"])
    for i, name in enumerate(cfg["names"][:6]):
        for j, step in enumerate(STEPS):
            x = np.stack((seed, seed))
            x[:, i] += np.array((1., -1.))*step*scale[i]
            cube, status = compute(x[:, :6])
            save(out, f"diff_{i}_{j}", x=x, c=cube, step=step, status=status)
        print("Central differences", name, flush=True)


def analyze(source, seed, data):
    import jax
    from target import build_target

    assert jax.default_backend() == "cpu" and jax.config.x64_enabled
    spec = json.loads((HERE.parents[1]/"nuisance.json").read_text())
    names, _, scale, score, _ = build_target(data, spec)
    with np.load(seed) as d:
        x = d["x"]
        jac = d["jac"]
        c = d["c"]
        force = d["force"]

    with np.load(source/"fused_0.npz") as a:
        primal = a["c"]

    def read(i, j):
        with np.load(source/f"diff_{i}_{j}.npz") as d:
            assert float(d["step"]) == STEPS[j] and (d["status"][..., 0] == 0).all()
            return d["x"], d["c"]

    return checks(x, jac, c, force, primal, read, score, names, scale)


def checks(x, jac, c, force, primal, read, score, names, scale):
    import jax
    import jax.numpy as jnp

    @jax.jit
    def directional(y, spectra, dx, dc):
        return jax.jvp(score, (y, spectra), (dx, dc))[1]

    ell = np.arange(2509)
    weight = ell*(ell+1)/(2.*np.pi)
    result = {}
    primal_shift = float(np.max(abs((primal-c)*weight)))
    for i, name in enumerate(names[:6]):
        dx = np.zeros_like(x)
        dx[:, i] = scale[i]
        dc = jac[i]*scale[i]
        ad = np.asarray(directional(jnp.asarray(x), jnp.asarray(c), jnp.asarray(dx), jnp.asarray(dc)))[0]
        gold = force[0, i]*scale[i]
        np.testing.assert_allclose(ad[[0, 1, 3]].sum(), gold, rtol=1.e-8, atol=1.e-8)
        rows = []
        for j, step in enumerate(STEPS):
            y, spectra = read(i, j)
            expected = x[0] + np.array([[1.], [-1.]])*dx[0]*step
            np.testing.assert_allclose(y, expected, rtol=0., atol=1.e-12)
            parts = np.asarray(score(y, spectra))
            fd = (parts[0]-parts[1])/(2.*step)
            discrepancy = fd-ad
            dcl = (spectra[0]-spectra[1])/(2.*step)
            residual = (dcl-dc[0])*weight
            rel = np.linalg.norm(residual, axis=1)/np.linalg.norm(dc[0]*weight, axis=1)
            rows.append(dict(step=step, finite_difference=fd.tolist(),
                             abs_smooth_force=float(abs(discrepancy[[0, 1, 3]].sum())),
                             abs_per_smooth_component=abs(discrepancy[[0, 1, 3]]).tolist(),
                             lowE_jump=float(parts[0, 2]-parts[1, 2]),
                             relative_Dl_per_channel=rel.tolist(),
                             max_abs_TE_Dl=float(np.max(abs(residual[3])))))
        result[name] = dict(smooth_ad=float(gold), estimates=rows, components_ad=ad.tolist())
    return dict(seed_max_delta_Dl=primal_shift, checks=result, channel_order=["TT", "EE", "BB", "TE"],
                component_order=["Plik", "Commander", "SimAll", "prior"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("seed", type=Path)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    opts = parser.parse_args()
    stats = analyze(opts.source, opts.seed, opts.data)
    opts.out.write_text(json.dumps(stats, indent=2, allow_nan=False)+"\n")
