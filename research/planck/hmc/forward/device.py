"""Matched forward measurements of the adaptive CUDA evolution and the two projections."""

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from boltzmann import host_background, prepare, stages
from common import fixture, measured, save, snapshot
from projection.angular import geometry
from projection.lensed import projector, table_bytes
from research.planck.hmc.operator.device.coefficients import Grid
from research.planck.hmc.operator.device.options import Evolution
from research.planck.hmc.operator.device.stages import cuda_evolution


def run(out, rate=512, warp=False, mapped=False, cuda_projection=False, differences=False,
        evolution=Evolution()):
    dev = jax.devices()[0]
    assert dev.platform == "gpu" and jax.config.x64_enabled
    if (out / "summary.json").exists():
        raise FileExistsError("Choose a fresh output directory")
    rows = fixture()
    batches = [jax.device_put(p[:, :6], dev) for p in rows]
    model, setup = measured(lambda: prepare(
        batches[0], grid="sparse", implicit_jvp="shared", indexed_saves=True,
        compact_history=True, row_major=True))
    _, (bg, _, native) = stages(model, map_recombination=mapped)
    on_host = host_background(bg, dev)
    evolve, bind = measured(cuda_evolution, model.PE, Grid(rate), 0, warp, evolution)
    build, reuse = projector(model.SS, parts=6)
    geom, angular = measured(geometry, model.SS)
    report = dict(device=dev.device_kind, jax=jax.__version__, setup_s=setup, binding_s=bind,
                  warp_evolution=warp, map_recombination=mapped, evolution=evolution.options(),
                  modes=len(model.PE.k_axis_perturbations), transfer=len(model.SS.k_axis_transfer),
                  times=model.PE.specs["n_lna_PE"], rate=rate, angular_build_s=angular,
                  angular_MiB=sum(a.nbytes for a in geom)/2**20, radial_precision="float32",
                  batches=[])
    variants = ("native", "angular", "radial", "both")
    if cuda_projection:
        from projection.radial import projector as moving_projector, radial_data
        data, report["moving_grid_s"] = measured(radial_data, model.SS)
        fused, report["moving_binding_s"] = measured(moving_projector, model.SS, False)
        report["moving_table_MiB"] = sum(a.nbytes for a in data)/2**20
        variants += ("fused",)
    print("Initialized", report, flush=True)
    snapshot(out, report)
    radial = None
    redshifts = []
    for i, x in enumerate(batches):
        (z, _, _), t_bg = measured(on_host, x, False)
        (pt, _, status), t_pe = measured(evolve, z, None)
        redshifts.append(np.asarray(z[0].z_reion))
        info = np.asarray(status)
        if np.any(info[..., 0]) or np.any(info[..., 3] != report["times"]):
            raise RuntimeError(f"Evolution failed in batch {i}")
        row = dict(background_s=t_bg, pe_s=t_pe, trials=int(info[..., 1].sum()),
                   rejected=int(info[..., 2].sum()), max_trials=int(info[..., 1].max()))
        if radial is None:
            radial, report["radial_build_s"] = measured(build, z, pt, jnp.float32)
            report["radial_MiB"] = table_bytes(radial)/2**20
        print("Batch", i, row, flush=True)
        for name in variants if i in (0, 1, 4) else variants[::-1]:
            angles = geom if name in ("angular", "both", "fused") else None
            fn, prefix = (reuse, (radial,)) if name in ("radial", "both") else (native, ())
            if name == "fused":
                fn, prefix = fused, (data,)
            (cube, _), elapsed = measured(fn, *prefix, z, None, None, pt, None, angles)
            assert cube.devices() == {dev} and cube.shape == (2, 4, 2509)
            save(out, f"{name}_{i}", c=cube)
            row[name] = dict(projection_s=elapsed, total_s=t_bg+t_pe+elapsed)
            print(i, name, row[name], flush=True)
        report["batches"].append(row)
        report["peak_MiB"] = dev.memory_stats()["peak_bytes_in_use"]/2**20
        snapshot(out, report)
    save(out, "inputs", rows=rows, z_reion=np.asarray(redshifts))
    if differences:
        from difference import generate

        def compute(x):
            z, _, _ = on_host(jax.device_put(x, dev), False)
            current, _, status = evolve(z, None)
            info = np.asarray(status)
            if np.any(info[..., 0]) or np.any(info[..., 3] != report["times"]):
                raise RuntimeError("Failed finite-difference trajectory")
            c, _ = fused(data, z, None, None, current, None, geom)
            return c, status
        generate(out, compute)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--rate", type=int, default=512)
    parser.add_argument("--warp-evolution", action="store_true")
    parser.add_argument("--map-recombination", action="store_true")
    parser.add_argument("--cuda-projection", action="store_true")
    parser.add_argument("--differences", action="store_true")
    Evolution.arguments(parser)
    args = parser.parse_args()
    evolution = Evolution.parse(args, parser)
    if args.differences and not args.cuda_projection:
        parser.error("--differences requires --cuda-projection")
    run(args.out, args.rate, args.warp_evolution, args.map_recombination,
        args.cuda_projection, args.differences, evolution)
