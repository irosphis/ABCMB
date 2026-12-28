"""Measure combined and native forward paths using the same physical inputs."""

import argparse
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from boltzmann import host_background, prepare, stages
from common import fixture, measured, save, snapshot
from projection.lensed import projector, table_bytes


def run(out, chord=False):
    dev = jax.devices()[0]
    assert dev.platform == "gpu" and jax.config.x64_enabled
    points = fixture()
    batches = [jax.device_put(rows[:, :6], dev) for rows in points]
    model, setup = measured(lambda: prepare(
        batches[0], grid="sparse", implicit_jvp="cyclic" if chord else "colored", indexed_saves=True,
        compact_history=True, row_major=True))
    _, (background, _, native) = stages(model)
    on_host = host_background(background, dev)
    build, project = projector(model.SS, parts=6)
    names = ("cyclic", "host", "host_fp32") if chord else ("cyclic", "shared", "colored")
    report = dict(jax=jax.__version__, device=dev.device_kind, setup_s=setup,
                  modes=len(model.PE.k_axis_perturbations), transfer=len(model.SS.k_axis_transfer),
                  times=model.PE.specs["n_lna_PE"], linear_precision="fp64", radial_precision="fp32",
                  cache_parts=6, batches=[])
    snapshot(out, report)
    print("Setup", setup, flush=True)
    solves = {}
    if chord:
        report["linear_precision"] = dict(cyclic="fp64", host="fp64", host_fp32="fp32")
    for name in names:
        if chord:
            # A primal chord step needs one preconditioner. The four extra
            # node factors needed by the implicit JVP are never requested.
            precision = report["linear_precision"][name]
            variant = eqx.tree_at(lambda m: m.PE.specs["linear_precision"], model, precision)
        else:
            variant = eqx.tree_at(lambda m: m.PE.specs["implicit_jvp"], model, name)
        _, (_, solves[name], _) = stages(variant)
    table = None
    redshifts = []
    for i, batch in enumerate(batches):
        entry = {}
        # Alternate order after warming the compiled solves. Measure each
        # end-to-end path from its own background and synchronize every stage.
        order = names if i in (0, 1, 4) else names[::-1]
        for name in order:
            control = name == "cyclic"
            first = background if control else on_host
            (z, _, _), bg = measured(first, batch, False)
            if control:
                redshifts.append(np.asarray(z[0].z_reion))
            (pt, _), pe = measured(solves[name], z, None)
            if not control:
                if table is None:
                    table, report["cache_build_s"] = measured(build, z, pt, jnp.float32)
                    report["table_MiB"] = table_bytes(table) / 2**20
                (cube, _), cls = measured(project, table, z, None, None, pt, None)
            else:
                (cube, _), cls = measured(native, z, None, None, pt, None)
            assert cube.devices() == {dev} and cube.shape == (2, 4, 2509)
            save(out, f"{name}_{i}", c=cube)
            row = dict(background_s=bg, pe_s=pe, projection_s=cls, total_s=bg + pe + cls)
            # The native projection is needed at HMC endpoints. Retain it
            # separately, outside the measured combined call.
            if not control:
                (reference, _), elapsed = measured(native, z, None, None, pt, None)
                save(out, f"{name}_native_{i}", c=reference)
                row.update(native_projection_s=elapsed, native_total_s=bg + pe + elapsed)
            entry[name] = row
            print(i, name, row, flush=True)
            del pt
        report["batches"].append(entry)
        report["peak_MiB"] = dev.memory_stats()["peak_bytes_in_use"] / 2**20
        snapshot(out, report)
    save(out, "inputs", rows=points, z_reion=np.asarray(redshifts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--chord", action="store_true",
                        help="Keep one primal factorization and compare FP64 and FP32 Schur solves")
    opts = parser.parse_args()
    run(opts.out, opts.chord)
