"""Synchronized forward spectra using the same ABCMB settings as the HMC run."""

import argparse
from pathlib import Path

import equinox as eqx
import jax
import numpy as np

from boltzmann import prepare, stages
from common import fixture, measured, save, snapshot


def run(out, profile, host):
    assert jax.default_backend() == "gpu" and jax.config.x64_enabled
    rows = fixture()
    batches = [jax.device_put(p[:, :6]) for p in rows]
    model, setup = measured(lambda: prepare(
        batches[0], grid="sparse", implicit_jvp="cyclic", indexed_saves=True,
        compact_history=True, row_major=True))
    _, (background, evolve, project) = stages(model)
    data = dict(device=jax.devices()[0].device_kind, jax=jax.__version__, setup_s=setup,
                modes=len(model.PE.k_axis_perturbations), transfer_modes=len(model.SS.k_axis_transfer),
                times=model.PE.specs["n_lna_PE"], batches=[])
    print("ABCMB setup", data, flush=True)
    snapshot(out, data)
    backgrounds, redshifts = [], []
    for i, x in enumerate(batches):
        (z, dz, dp), bg = measured(background, x, False)
        backgrounds.append(z)
        redshifts.append(np.asarray(z[0].z_reion))
        (pt, dpt), pe = measured(evolve, z, dz)
        (cube, _), cls = measured(project, z, dz, dp, pt, dpt)
        assert cube.shape == (2, 4, 2509)
        save(out, f"fp64_{i}", c=cube)
        timing = dict(background_s=bg, pe_s=pe, cls_s=cls, total_s=bg + pe + cls)
        print("ABCMB", i, timing, flush=True)
        data["batches"].append(timing)
        snapshot(out, data)
    save(out, "inputs", rows=rows, z_reion=np.asarray(redshifts))
    for mode in ("mixed", "fp32"):
        variant = eqx.tree_at(lambda obj: obj.PE.specs["linear_precision"], model, mode)
        _, (_, integrate, _) = stages(variant)
        data[mode] = []
        for i, z in enumerate(backgrounds):
            (pt, dpt), pe = measured(integrate, z, None)
            (cube, _), cls = measured(project, z, None, None, pt, dpt)
            save(out, f"{mode}_{i}", c=cube)
            print("ABCMB", mode, i, pe, cls, flush=True)
            data[mode].append(dict(pe_s=pe, cls_s=cls))
            snapshot(out, data)
    if host:
        # Time both transfers. The same FP64 perturbation and spectra
        # executables consume the background from either device.
        gpu, cpu = jax.devices("gpu")[0], jax.devices("cpu")[0]

        def on_host(x):
            with jax.default_device(cpu):
                state = background(jax.device_put(x, cpu), False)
            assert all(t.devices() == {cpu} for t in jax.tree.leaves(state) if eqx.is_array(t))
            return jax.device_put(state, gpu)

        data["host"] = []
        for i, x in enumerate(batches):
            (z, dz, dp), bg = measured(on_host, x)
            (pt, dpt), pe = measured(evolve, z, dz)
            (cube, _), cls = measured(project, z, dz, dp, pt, dpt)
            save(out, f"host_{i}", c=cube)
            row = dict(background_s=bg, pe_s=pe, cls_s=cls, total_s=bg + pe + cls)
            print("Host background", i, row, flush=True)
            data["host"].append(row)
            snapshot(out, data)
    if profile:
        # Keep profiler overhead separate from all reported timings.
        print("Tracing FP64 evolution", flush=True)
        with jax.profiler.trace(str(profile)):
            jax.block_until_ready(evolve(backgrounds[1], None))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--host", action="store_true")
    opts = parser.parse_args()
    run(opts.out, opts.profile, opts.host)
