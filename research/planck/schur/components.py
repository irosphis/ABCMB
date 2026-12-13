"""Synchronized decomposition of the same two-chain transition used by sample.py."""

import json
import os
from pathlib import Path
from time import perf_counter

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from abcmb import species
from abcmb.main import Model
from abcmb.utils.batching import stack_batch

from sample import CONFIG, SEED, kernel, params, propose
from target import HIGH, LOW, build_target

OUT = Path("out")
OUT.mkdir(exist_ok=True)


def timed(f, *xs):
    jax.block_until_ready(xs)
    t = perf_counter()
    value = jax.block_until_ready(f(*xs))
    return value, perf_counter() - t


def write(name, data):
    tmp = OUT / (name + ".part")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
    tmp.replace(OUT / (name + ".json"))


def main():
    device = jax.devices()[0]
    assert jax.config.x64_enabled and device.platform == "gpu"
    names, center, scale, score, _ = build_target(
        Path(os.getenv("PLANCK_DATA", "data")), json.loads(CONFIG.read_text())
    )
    x = np.tile(center, (2, 1))
    x[:, :6] += np.array([-0.45, 0.45])[:, None] * scale[:6]
    x, scale = jax.device_put((x, scale), device)
    opts = json.loads(os.getenv("SOLVER_OPTIONS", "{}"))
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
        map_chunks=True,
        **opts,
    )
    t = perf_counter()
    m = model.prepare_jit([params(row) for row in x])
    pe = m.PE
    ks = pe.k_axis_perturbations
    assert len(ks) == 601
    grid = jnp.pad(ks, (0, 5), mode="edge").reshape(6, 101)
    chunks = [grid[i] for i in range(6)]
    info = dict(
        prepare_s=perf_counter() - t,
        device=device.device_kind,
        seed=SEED,
        chains=2,
        names=names,
        k=601,
        smoke=False,
        options=opts,
        blocks=[],
        rounds=[],
    )
    print("Prepared", info["prepare_s"], flush=True)

    @eqx.filter_jit
    def background(rows):
        p, *_ = stack_batch([m.add_derived_parameters(params(row)) for row in rows], shard=False)
        bg, _ = m.get_BG_batched(p)
        return pe._lna_grid_vmapped(bg, p), (bg, p)

    @eqx.filter_jit
    def spectra(tables, lna, args):
        joined = jax.tree.map(lambda *a: jnp.concatenate(a, axis=-1)[..., :601], *tables)
        pt = eqx.tree_at(lambda tab: tab.lna, joined, lna)
        cls = m._cls_vmapped(pt, *args)
        cmb = jnp.stack([cls[i] for i in [0, 2, 4, 1]], axis=1)
        return jnp.pad(cmb, [(0, 0), (0, 0), (2, 0)]) * (2.7255e6) ** 2, cls[3]

    @jax.jit
    def candidate(rows, key, init):
        _, child = jax.random.split(key)
        slow = scale.at[6:].set(0.0)
        q = jnp.where(init, rows, rows + propose(jax.random.split(child, 2), slow))
        inside = jnp.all((q[:, :6] >= LOW) & (q[:, :6] <= HIGH), axis=1)
        return jnp.where(inside[:, None], q, rows)

    @jax.jit
    def update(st, init, theory):
        return kernel(lambda _: theory, score, scale)(st, init)

    state = (x, jnp.zeros((2, 4)), jnp.zeros((2, 4, 2509)), jax.random.PRNGKey(SEED))
    history = []
    for i in range(6):
        times = {}
        init = jnp.array(i == 0)
        q, times["proposal"] = timed(candidate, state[0], state[3], init)
        (lna, args), times["background"] = timed(background, q)
        if not i:
            print("Background", times["background"], flush=True)
        times["slabs"] = []
        tables = []
        for j, k in enumerate(chunks):
            tab, s = timed(pe._table_chunk, k, lna, args)
            tables.append(tab)
            times["slabs"].append(s)
            if not i:
                print("Initial slab", j, s, flush=True)
        times["perturbations"] = sum(times["slabs"])
        cmb, times["spectra"] = timed(spectra, tuple(tables), lna, args)
        (state, h), times["metropolis"] = timed(update, state, init, cmb)
        times["total"] = sum(
            times[k] for k in ("proposal", "background", "perturbations", "spectra", "metropolis")
        )
        np.testing.assert_allclose(q, h["proposal"], rtol=0.0, atol=1.0e-12)
        assert (
            np.isfinite(np.asarray(h["spectra"])).all()
            and np.isfinite(np.asarray(h["tested"][..., :3])).all()
        )
        assert h["spectra"].shape == (2, 4, 2509) and h["pp"].shape == (2, 2507)
        assert all(a.devices() == {device} for a in jax.tree.leaves((state, h)))
        history.append(jax.device_get(h))
        info["rounds"].append(times)
        print("Round", i, times, flush=True)
        if i % 2:
            label = i // 2
            np.savez(OUT / f"split_{label}.npz", **jax.tree.map(lambda *a: np.stack(a), *history))
            history = []
            info["blocks"].append(
                dict(index=label, seconds=sum(d["total"] for d in info["rounds"][-2:]))
            )
            write("split", info)

    np.savez(
        OUT / "split_checkpoint.npz",
        x=state[0],
        score=state[1],
        cube=state[2],
        key=state[3],
        label="split",
        next_block=3,
    )
    _, cold = timed(score, state[0], state[2])
    info["score_first_s"] = cold
    info["score_s"] = [timed(score, state[0], state[2])[1] for _ in range(15)]
    write("split", info)
    print("Planck score hot median", np.median(info["score_s"]), flush=True)
    if os.getenv("TRACE_SLAB", "1") == "1":
        options = jax.profiler.ProfileOptions()
        options.host_tracer_level = 0
        options.python_tracer_level = 0
        options.enable_hlo_proto = False
        print("Trace started", flush=True)
        with jax.profiler.trace("profile", profiler_options=options):
            _, seconds = timed(pe._table_chunk, chunks[0], lna, args)
        print("Trace saved", seconds, flush=True)


if __name__ == "__main__":
    main()
