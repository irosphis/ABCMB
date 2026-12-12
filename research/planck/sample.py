"""Fixed-length blocks of slow/fast random-walk Metropolis for Planck 2018."""

import argparse
import hashlib
import json
import re
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from abcmb import species
from abcmb.main import Model
from abcmb.utils import constants
from blackjax.mcmc.proposal import static_binomial_sampling

from target import HIGH, LOW, build_target

SEED = 20261204
FAST = 4
BLOCK = 2
CONFIG = Path(__file__).with_name("nuisance.json")


def params(row):
    return dict(
        omega_b=row[0],
        omega_cdm=row[1],
        h=row[2],
        tau_reion=row[3],
        A_s=jnp.exp(row[4]) * 1e-10,
        n_s=row[5],
        YHe=0.2454006,
        TCMB0=2.7255 * constants.kB,
        N_nu_massive=1,
        m_nu_massive=0.06,
        Neff=3.046,
        T_nu_massive=0.71611,
    )


def propose(keys, scale):
    def draw(k):
        return jax.random.normal(k, scale.shape, dtype=jnp.float64)

    return jax.vmap(draw)(keys) * scale


def accept(keys, old, new):
    def one(k, a, b):
        logratio = (b - a).sum()
        _, (take, prob, _) = static_binomial_sampling(k, logratio, False, True)
        return take, prob

    return jax.vmap(one)(keys, old, new)


def kernel(theory, score, scale, fixed_fast=None):
    slow, fast = scale.at[6:].set(0.0), scale.at[:6].set(0.0)

    def one_step(state, init):
        x, comp, cube, key = state
        batch = len(x)

        # Same draw order as the previous Python sampler, including the two-chain split.
        def split(carry, _):
            carry, child = jax.random.split(carry)
            return carry, jax.random.split(child, batch)

        next_key, keys = jax.lax.scan(split, key, None, length=2 * (1 + FAST))
        proposal = jnp.where(init, x, x + propose(keys[0], slow))
        inside = jnp.all((proposal[:, :6] >= LOW) & (proposal[:, :6] <= HIGH), axis=1)
        candidate, pp = theory(jnp.where(inside[:, None], proposal, x))
        candidate_score = score(proposal, candidate)
        take, prob = accept(keys[1], comp, candidate_score)
        take = init | take
        x = jnp.where(take[:, None], proposal, x)
        comp = jnp.where(take[:, None], candidate_score, comp)
        cube = jnp.where(take[:, None, None], candidate, cube)

        def nuisance(pair, ks):
            x, c = pair
            if fixed_fast is None:
                p = x + propose(ks[0], fast)
                nc = score(p, cube)
            else:
                transform, lo, hi = fixed_fast
                # Matrix fixed before sampling, so the increment remains symmetric.
                z = propose(ks[0], jnp.ones_like(fast))[:, 6:]
                q = x[:, 6:] + z @ transform.T
                inside = jnp.all((q >= lo) & (q <= hi), axis=-1)
                p = x.at[:, 6:].set(jnp.where(inside[:, None], q, x[:, 6:]))
                nc = score(p, cube)
                nc = nc.at[:, -1].set(jnp.where(inside, nc[:, -1], -jnp.inf))
            accept_fast, prob = accept(ks[1], c, nc)
            return (
                jnp.where(accept_fast[:, None], p, x),
                jnp.where(accept_fast[:, None], nc, c),
            ), (nc, accept_fast, prob)

        def skip(pair):
            return pair, (
                jnp.broadcast_to(comp, (FAST, *comp.shape)),
                jnp.zeros((FAST, batch), bool),
                jnp.zeros((FAST, batch), x.dtype),
            )

        (x, comp), (tests, ftake, fprob) = jax.lax.cond(
            init,
            skip,
            lambda p: jax.lax.scan(nuisance, p, keys[2:].reshape(FAST, 2, batch, 2)),
            (x, comp),
        )
        outputs = dict(
            x=x,
            score=comp,
            proposal=proposal,
            slow=take,
            fast=ftake,
            slow_prob=prob,
            fast_prob=fprob,
            tested=jnp.concatenate((candidate_score[None], tests)),
            spectra=candidate,
            pp=pp,
            init=init,
        )
        return (x, comp, cube, jnp.where(init, key, next_key)), outputs

    return one_step


def save(path, **arrays):
    tmp = path.with_suffix(".part")
    with tmp.open("wb") as f:
        np.savez(f, **arrays)
    tmp.replace(path)


def load_fast(path, names, schema):
    with np.load(path) as z:
        if z["names"].tolist() != names[6:]:
            raise ValueError("Mismatched Planck nuisance parameters")
        matrix = z["correlated"]
    n = len(names) - 6
    if (
        matrix.shape != (n, n)
        or not np.isfinite(matrix).all()
        or np.linalg.matrix_rank(matrix) != n
    ):
        raise ValueError("Need a finite full-rank square transform")
    priors = [schema[k]["prior"] for k in names[6:]]
    lower = np.array([p.get("min", -np.inf) for p in priors])
    upper = np.array([p.get("max", np.inf) for p in priors])
    return tuple(map(jnp.asarray, (matrix, lower, upper)))


def main(a):
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    if not re.fullmatch(r"[A-Za-z0-9_-]+", a.label) or min(a.blocks, a.chunk) < 1:
        raise ValueError("Expected a simple run label and positive block and chunk sizes")
    if not a.resume and any(
        (out / f"{a.label}{suffix}").exists() for suffix in [".json", "_0.npz", "_checkpoint.npz"]
    ):
        raise FileExistsError("Select a fresh label, output directory or valid checkpoint")
    dev = jax.devices()[0]
    if not jax.config.x64_enabled or dev.platform != "gpu":
        raise RuntimeError("This benchmark needs a GPU with JAX_ENABLE_X64=1")
    names, center, scale, score, _ = build_target(Path(a.data), json.loads(CONFIG.read_text()))
    assert len(names) == 27
    x = np.tile(center, (a.chains, 1))
    x[:, :6] += np.array([-0.45, 0.45, -0.25, 0.25])[: a.chains, None] * scale[:6]
    model = Model(
        user_species=(species.MassiveNeutrino,),
        lensing=True,
        l_max=2508,
        k_max=0.5,
        rsa=True,
        input_tau_reion=True,
        nonlinear="",
        bbn_type="",
        k_pivot=0.05,
        **a.options,
    )
    nk = len(model.PE.k_axis_perturbations)
    assert nk == 601
    initial = (x, np.zeros((a.chains, 4)), np.zeros((a.chains, 4, 2509)), jax.random.PRNGKey(SEED))
    label = a.label
    start_block = 0
    identity = dict(
        names=names,
        chains=a.chains,
        loop=a.loop,
        chunk=a.chunk,
        options=a.options,
        prior_sha256=hashlib.sha256(CONFIG.read_bytes()).hexdigest(),
        map_sha256=hashlib.sha256(Path(a.nuisance_map).read_bytes()).hexdigest()
        if a.nuisance_map
        else None,
    )
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    if a.resume:
        with np.load(a.resume) as z:
            if (
                z["label"].item() != label
                or z["x"].shape != x.shape
                or z["config"].item() != digest
            ):
                raise ValueError("Checkpoint configuration mismatch")
            initial = tuple(z[k] for k in ["x", "score", "cube", "key"])
            start_block = int(z["next_block"])
            if (out / f"{label}_{start_block}.npz").exists():
                raise FileExistsError("Refusing to overwrite a previously sampled block")
            if a.blocks <= start_block:
                raise ValueError("Increase the total number of blocks to resume")
    state = jax.device_put(initial, dev)
    scale = jax.device_put(scale, dev)
    start = time.perf_counter()
    model = model.prepare_jit([params(row) for row in jax.device_put(x[:2], dev)])

    def theory(rows):
        result = model.run_parallel_cosmologies(
            [params(row) for row in rows], shard=False, k_chunk_size=a.chunk
        )
        cls = jnp.stack((result.ClTT, result.ClEE, result.ClBB, result.ClTE), axis=1)
        return jnp.pad(cls, [(0, 0), (0, 0), (2, 0)]) * (2.7255e6) ** 2, result.Clpp

    prep = time.perf_counter() - start
    info = dict(
        loop=a.loop,
        options=a.options,
        label=label,
        seed=SEED,
        device=dev.device_kind,
        config=digest,
        chains=a.chains,
        chunk=a.chunk,
        k=nk,
        names=names,
        prepare_s=prep,
        blocks=[],
        start_block=start_block,
    )
    print("Ready", label, prep, flush=True)
    events = []

    def monitor(event, dt, **kw):
        if event == "/jax/core/compile/backend_compile_duration":
            events.append(float(dt))

    jax.monitoring.register_event_duration_secs_listener(monitor)
    fixed_fast = None
    if a.nuisance_map:
        fixed_fast = load_fast(a.nuisance_map, names, json.loads(CONFIG.read_text()))
        info["nuisance_map_sha256"] = hashlib.sha256(Path(a.nuisance_map).read_bytes()).hexdigest()
    step = kernel(theory, score, scale, fixed_fast)
    if a.loop == "scan":
        advance = jax.jit(lambda st, flags: jax.lax.scan(step, st, flags))
    else:
        single = jax.jit(step)

        def advance(st, flags):
            results = []
            for index in range(BLOCK):
                st, row = single(st, flags[index])
                results.append(row)
            return st, jax.tree.map(lambda *vs: jnp.stack(vs), *results)

    for i in range(start_block, a.blocks):
        flags = jax.device_put(np.arange(BLOCK) + i * BLOCK == 0, dev)
        jax.block_until_ready((flags, state))
        events.clear()
        t = time.perf_counter()
        state, history = jax.block_until_ready(advance(state, flags))
        elapsed = time.perf_counter() - t
        row = dict(
            index=i, seconds=elapsed, xla_s=sum(events), events=len(events), wall=time.time()
        )
        row["cache"] = (advance if a.loop == "scan" else single)._cache_size()
        assert all(q.devices() == {dev} for q in jax.tree.leaves((state, history)))
        h = jax.device_get(history)
        assert h["spectra"].dtype == np.float64 and h["spectra"].shape == (BLOCK, a.chains, 4, 2509)
        for field in ("x", "score", "spectra", "pp", "proposal", "slow_prob", "fast_prob"):
            if not np.isfinite(h[field]).all():
                raise RuntimeError("Invalid " + field)
        assert np.isfinite(h["tested"][..., :3]).all() and not np.isnan(h["tested"]).any()
        save(out / f"{label}_{i}.npz", **h)
        save(
            out / f"{label}_checkpoint.npz",
            x=state[0],
            score=state[1],
            cube=state[2],
            key=state[3],
            label=label,
            config=digest,
            next_block=i + 1,
        )
        info["blocks"].append(row)
        report = f"{label}_from_{start_block}.json" if start_block else f"{label}.json"
        (out / report).write_text(json.dumps(info, indent=2))
        print(label, row, "accepted", h["slow"].tolist(), flush=True)
    if not a.resume and a.blocks > 1:
        assert all(b["cache"] == 1 and b["events"] == 0 for b in info["blocks"][1:])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("loop", choices=["scan", "python"])
    ap.add_argument("--chains", type=int, choices=[1, 2, 4], default=2)
    ap.add_argument("--chunk", type=int, default=601)
    ap.add_argument("--blocks", type=int, default=3)
    ap.add_argument("--label")
    ap.add_argument("--resume")
    ap.add_argument("--data", default="data")
    ap.add_argument("--nuisance-map", default="")
    ap.add_argument("--output", default="out")
    ap.add_argument("--options", type=json.loads, default={})
    args = ap.parse_args()
    args.label = args.label or args.loop
    main(args)
