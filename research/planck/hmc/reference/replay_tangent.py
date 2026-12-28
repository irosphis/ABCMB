"""Replay every Metropolis draw and audit saved proposals on a CPU with JAX x64."""

import argparse
import hashlib
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import expit

from dynamics import amplitude_coordinates, coordinates
from lowe_force import LowEForce
from samples import blocks, gpu, read_json
from tangent import Taylor, dynamics
from target import HIGH, LOW, build_target

SPEC = read_json(Path(__file__).resolve().parents[2]/"nuisance.json")


def uniforms(key, chains, count, size):
    """Draw the full sequence from the original seed independently of the chain."""
    def step(k, _):
        k, pk, ak = jax.random.split(k, 3)
        p = jax.vmap(lambda t: jax.random.normal(t, (size,), dtype=jnp.float64))(
            jax.random.split(pk, chains))
        keys = jax.random.split(ak, chains)
        u = jax.vmap(lambda t: jax.random.uniform(t, (), dtype=jnp.float64))(keys)
        return k, (k, keys, p, u)
    _, draws = jax.lax.scan(step, key, None, length=count)
    return jax.device_get(draws)


def physical(z, root, names, center, scale, amplitude=False):
    """Independent coordinate and Jacobian calculation."""
    q = z @ root.T
    x = center+q*scale
    ld = np.broadcast_to(np.log(scale), q.shape).copy()
    for i, name in enumerate(names):
        if i < 6:
            a, b = LOW[i], HIGH[i]
        else:
            p = SPEC[name]["prior"]
            if p.get("dist") == "norm":
                continue
            a, b = p["min"], p["max"]
        f = (center[i]-a)/(b-a)
        gain = scale[i]/((b-a)*f*(1.-f))
        v = np.log(f/(1.-f))+gain*q[..., i]
        if amplitude and i == 4:
            ridge = center[4]+2.*(x[..., 3]-center[3])
            v = np.log((ridge-a)/(b-ridge))+gain*(
                q[..., 4]-2.*scale[3]*q[..., 3]/scale[4])
        x[..., i] = a+(b-a)*expit(v)
        ld[..., i] = np.log((b-a)*gain)-np.logaddexp(0., v)-np.logaddexp(0., -v)
    return x, ld.sum(-1)


def audit(folder, data):
    if jax.default_backend() != "cpu" or not jax.config.x64_enabled:
        raise ValueError("Use JAX_PLATFORMS=cpu and JAX_ENABLE_X64=true")
    report = read_json(folder/"summary.json")
    cfg = report["config"]
    _, info = gpu(folder)
    chunks = list(blocks(folder))
    a = {k: np.concatenate([chunk[k] for chunk in chunks]) for k in chunks[0]}
    n, chains, dim = a["z"].shape
    names, center, scale, score, _ = build_target(data, SPEC)
    if names != cfg["names"]:
        raise ValueError("Parameter order does not match the target")
    np.testing.assert_array_equal(center, cfg["center"])
    np.testing.assert_array_equal(scale, cfg["scale"])
    anchor = folder/"anchor.npz"
    if hashlib.sha256(anchor.read_bytes()).hexdigest() != report["anchor_sha256"]:
        raise ValueError("Invalid proposal coefficients")
    with np.load(anchor) as f:
        root = f["root"]
        local = Taylor(*(jnp.asarray(f[k]) if k in f else None for k in Taylor._fields))
    amplitude = cfg.get("amplitude", False)
    refresh = cfg.get("foreground", 0)
    if refresh:
        from foreground import conditional, kernel, refresh_keys, triangular_root
        root = np.asarray(triangular_root(root))
        prepare, lo, hi, _ = conditional(data, names, center, SPEC)
        foreground = kernel(prepare, lo, hi, score, refresh)
    with np.load(folder/"seed.npz") as f:
        seed = dict(f)
    max_error = {}

    def check(label, predicted, stored, limit=2.e-9):
        err = float(np.max(np.abs(np.asarray(predicted)-stored)))
        max_error[label] = max(max_error.get(label, 0.), err)
        np.testing.assert_allclose(predicted, stored, atol=limit, rtol=0., err_msg=label)

    key = jax.random.PRNGKey(cfg["seed"])
    np.testing.assert_array_equal(key, seed["key"])
    initial = .55*np.random.default_rng(cfg["seed"]+1).normal(size=(chains, dim))
    check("seed_z", initial, seed["z"], 0.)
    keys, test, p, u = uniforms(key, chains, n, dim)
    np.testing.assert_array_equal(a["key"], keys)
    np.testing.assert_array_equal(a["keys"], test)
    check("momentum", p, a["p0"], 1.e-12)
    for state, z, x in ((seed, "z", "x"), (a, "proposal", "y")):
        xyz, ld = physical(state[z], root, names, center, scale, amplitude)
        check("normalized_position", xyz/scale, state[x]/scale)
        check("log_jacobian", ld, state["ld"])
    old = np.concatenate([seed["parts"][None], a["parts"][:-1]])
    z = np.concatenate([seed["z"][None], a["z"][:-1]])
    _, ld0 = physical(z, root, names, center, scale, amplitude)
    delta = ((a["raw"]-old).sum(-1)+ld-ld0
             +.5*np.sum(p**2-a["p1"]**2, axis=-1))
    check("log_acceptance", delta, a["delta"])
    take = u < np.exp(np.minimum(delta, 0.))
    np.testing.assert_array_equal(take, a["accept"])
    remove = delta-(a["raw"]-old)[:, :, 2]
    omit = u < np.exp(np.minimum(remove, 0.))
    if refresh:
        fg_x, fg_ld = physical(a["fg_z"], root, names, center, scale, amplitude)
        check("foreground_normalized_x", fg_x/scale, a["fg_y"]/scale)
        check("foreground_jacobian", fg_ld, a["fg_ld"])
        fg_keys = jax.vmap(lambda i: refresh_keys(cfg["seed"], i, chains))(jnp.arange(n))
        def uniform(k):
            return jax.random.uniform(jax.random.split(k, 2)[1], (), dtype=jnp.float64)
        u_fg = np.asarray(jax.vmap(jax.vmap(uniform))(fg_keys))
        accepted = (a["fg_count"] > 0) & (u_fg < np.exp(np.minimum(a["fg_delta"], 0.)))
        np.testing.assert_array_equal(accepted, a["fg_accept"])
        prev = np.concatenate([seed["x"][None], a["x"][:-1]])
        intermediate = np.where(take[..., None], a["y"], prev)
        parts = np.where(take[..., None], a["raw"], old)
    low = LowEForce.read(data, names)
    encode, decode = coordinates(names, center, scale, SPEC)
    if amplitude:
        _, decode = amplitude_coordinates(encode, decode, center, scale)
    gradient, _ = dynamics(decode, score, low, cfg["steps"], coupled=amplitude)

    def kick(q):
        g, ok = gradient(q, root, local)
        return np.asarray(g), ~np.asarray(ok)

    def orbit(start, momentum):
        q, v = start.copy(), momentum.copy()
        g, _ = kick(q)
        bad = np.zeros(chains, dtype=int)
        for _ in range(cfg["steps"]):
            v += .5*cfg["dt"]*g
            q += cfg["dt"]*v
            g, flag = kick(q)
            bad += flag
            v += .5*cfg["dt"]*g
        return q, v, bad

    def verify_spectra(x, c, parts):
        result = np.asarray(score(x, c))
        check("components", result, parts)
        bins = c[:, 1, low.multipoles]*low.factor/x[:, low.calibration, None]**2
        if not np.all((bins >= 0.) & (bins < low.table.shape[1])):
            raise ValueError("Out of range SimAll index")
        raw = low.table[np.arange(len(low.factor)), np.floor(bins).astype(int)].sum(-1)
        check("direct_SimAll_lookup", raw, parts[:, 2], 1.e-11)

    verify_spectra(seed["x"], seed["c"], seed["parts"])
    check("initial_force", kick(initial)[0], seed["grad"])
    audited = []
    for file in sorted(folder.glob("spectra_*.npz")):
        i = int(file.stem.split("_")[1])
        if i >= n:
            continue
        with np.load(file) as f:
            check("saved_position", f["x"], a["y"][i], 0.)
            check("saved_components", f["raw"], a["raw"][i], 0.)
            verify_spectra(f["x"], f["c"], f["raw"])
            if refresh:
                retained = f["retained"]
                np.testing.assert_array_equal(retained[take[i]], f["c"][take[i]])
                verify_spectra(intermediate[i], retained, parts[i])
                values = foreground(fg_keys[i], intermediate[i], retained, parts[i])
                candidate, trial, decision, ratio, proposal, number, good = jax.device_get(values)
                check("foreground_x", candidate/scale, a["fg_y"][i]/scale, 2.e-7)
                check("foreground_components", trial, a["fg_raw"][i], 2.e-7)
                check("foreground_log_acceptance", ratio, a["fg_delta"][i], 2.e-7)
                check("foreground_log_proposal_ratio", proposal, a["fg_ratio"][i], 2.e-7)
                np.testing.assert_array_equal(decision, a["fg_accept"][i])
                np.testing.assert_array_equal(number, a["fg_count"][i])
                if not np.all(good):
                    raise ArithmeticError("Invalid replayed conditional distribution")
        q, v, flag = orbit(z[i], p[i])
        check("proposal_z", q, a["proposal"][i])
        check("proposal_p", v, a["p1"][i])
        np.testing.assert_array_equal(flag, a["fallback"][i])
        r, w, _ = orbit(a["proposal"][i], -a["p1"][i])
        check("reversed_z", r, z[i])
        check("reversed_p", w, -p[i])
        audited.append(i+1)
    return dict(decisions=n*chains, accepted=int(take.sum()),
                foreground_decisions=n*chains if refresh else 0,
                foreground_accepted=int(a["fg_accept"].sum()) if refresh else 0,
                different_without_raw_SimAll=int((omit != take).sum()),
                max_probability_change=float(np.max(abs(np.exp(np.minimum(remove, 0.))-a["prob"]))),
                audited_rounds=audited, audited_spectra=chains*(len(audited)+1),
                max_absolute_error=max_error, fallbacks=info["fallbacks"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--gpu", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    result = audit(args.gpu, args.data)
    args.out.write_text(json.dumps(result, allow_nan=False, indent=2)+"\n")
    print(result)
