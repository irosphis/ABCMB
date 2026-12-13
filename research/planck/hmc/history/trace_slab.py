"""Trace one production-sized batch of perturbations with all four active tangents."""
import argparse
import gzip
import json
import time
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from abcmb.utils.batching import jvp_stage
from boltzmann import prepare, stages
from target import CENTER, COSMO_SCALE


def main():
    assert jax.default_backend() == "gpu" and jax.config.x64_enabled
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--indexed-saves", action="store_true")
    args = parser.parse_args()
    Path("out").mkdir(exist_ok=False)
    if Path("profile").exists():
        raise FileExistsError("Choose a fresh working directory for each profile")
    t0 = time.perf_counter()
    rows = jnp.asarray(CENTER + np.array([[-0.45], [0.45]]) * COSMO_SCALE)
    model = prepare(rows, implicit_jvp=True, indexed_saves=args.indexed_saves)
    pe = model.PE
    print("prepared", time.perf_counter() - t0, flush=True)
    _, (bg, _, _) = stages(model)
    z, dz, _ = jax.block_until_ready(bg(rows, True))
    print("background", time.perf_counter() - t0, flush=True)

    @eqx.filter_jit
    def slab(k, z, dz):
        lna, dlna = jvp_stage(pe._lna_grid_vmapped, z, dz)
        return jvp_stage(eqx.Partial(pe._table_chunk, k), (lna, z), (dlna, dz))

    k = pe.k_axis_perturbations[:101]
    start = time.perf_counter()
    f = slab.lower(k, z, dz).compile()
    seconds = time.perf_counter() - start
    print("compiled", seconds, flush=True)
    with gzip.open("out/hlo.txt.gz", "wt") as out:
        for line in f.compiled.as_text().splitlines():
            if any(op in line for op in (" fusion(", " custom-call(", " copy(",
                                         " scatter(", " transpose(")):
                out.write(line[:2800] + "\n")
    timings = []
    for _ in range(3):
        start = time.perf_counter()
        output = jax.block_until_ready(f(k, z, dz))
        timings.append(time.perf_counter() - start)
        print("slab", timings[-1], flush=True)
    info = dict(indexed_saves=args.indexed_saves, compile_s=seconds, seconds=timings, device=jax.devices()[0].device_kind,
                k=101, chains=2, directions=4, saved_times=pe.specs['n_lna_PE'])
    assert all(np.isfinite(a).all() for a in jax.tree.leaves(output) if eqx.is_array(a))
    Path("out/slab.json").write_text(json.dumps(info, indent=2))
    with jax.profiler.trace("profile"):
        jax.block_until_ready(f(k, z, dz))
    print("trace ready", flush=True)


if __name__ == "__main__":
    main()
