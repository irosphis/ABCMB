"""Score a reusable projection on real Planck inputs and compute all six spectral JVPs."""

import argparse
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np

from boltzmann import host_background, prepare, stages
from lensed import projector, table_bytes
from score import make_force, pullback
from target import build_target


def main(opts):
    hmc = Path(__file__).resolve().parents[1]
    x = jnp.asarray(json.loads((hmc / "stage/points.json").read_text())["seed_x"])
    spec = json.loads((hmc.parent / "nuisance.json").read_text())
    names, _, scale, score, _ = build_target(opts.data, spec)
    points = json.loads((hmc / "stage/points.json").read_text())
    assert names == points["names"] and jax.config.x64_enabled
    np.testing.assert_array_equal(scale, points["scale"])
    if opts.repeats < 1:
        raise ValueError("At least one timed call is required")
    device = jax.devices()[0]
    out = opts.out
    out.mkdir(exist_ok=False, parents=True)
    report = dict(device=jax.devices()[0].device_kind, jax=jax.__version__,
                  scale=scale.tolist(), stream=opts.stream, block=opts.block, parts=opts.parts,
                  low=opts.low, taper=opts.taper, host_background=opts.host, repeats=opts.repeats, events={}, peak_MiB={})

    def timed(label, fn, *args):
        jax.block_until_ready(args)
        t = time.perf_counter()
        result = jax.block_until_ready(fn(*args))
        report["events"][label] = time.perf_counter() - t
        stats = device.memory_stats()
        if stats and "peak_bytes_in_use" in stats:
            report["peak_MiB"][label] = stats["peak_bytes_in_use"] / 2**20
        (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
        print(label, report["events"][label], flush=True)
        return result

    model = timed("prepare", lambda: prepare(
        x[:, :6], grid="sparse", implicit_jvp="cyclic", indexed_saves=True,
        compact_history=True, row_major=True))
    _, (background, evolve, native) = stages(model)
    if opts.host:
        background = host_background(background, jax.devices()[0])
    z, dz, dp = timed("background", background, x[:, :6], True)
    pt, dpt = timed("perturbations", evolve, z, dz)
    args = (z, dz, dp, pt, dpt)
    force = make_force(score)

    def save(name, cube, jac):
        parts, gx, gc = force(x, cube)
        arrays = jax.device_get(dict(x=x, c=cube, jac=jac, parts=parts, force=pullback(gx, gc, jac)))
        assert all(np.isfinite(a).all() for a in arrays.values())
        np.savez(out / (name + ".npz"), **arrays)

    def measure(name, fn, *prefix):
        def call(label, inputs):
            timed(label + "_first", fn, *prefix, *inputs)
            for i in range(opts.repeats):
                result = timed(f"{label}_warm_{i}", fn, *prefix, *inputs)
            assert result[0].devices() == {device}
            return result

        if opts.forward:
            primal, _ = call(name + "_forward", (z, None, None, pt, None))
            assert np.isfinite(np.asarray(primal)).all()
            np.savez(out / (name + "_forward.npz"), x=x, c=primal)
        save(name, *call(name + "_jac", args))

    if not opts.skip_native:
        measure("native", native)
    build, project, unlensed, lensed = projector(
        model.SS, block=opts.block, stream=opts.stream, split=True, low=opts.low, taper=opts.taper,
        parts=opts.parts)
    for mode in opts.tables:
        grid = timed(mode + "_build", build, z, pt, getattr(jnp, mode))
        report[mode + "_table_MiB"] = table_bytes(grid) / 2**20
        size = len(model.SS.lensing_ells_indices) * 4 * opts.block * grid[0].size
        report[mode + "_tile_MiB"] = size * np.dtype(mode).itemsize / 2**20
        measure(mode, project, grid)
        if opts.split_forward and mode == opts.tables[0]:
            for i in range(opts.repeats + 1):
                label = "first" if i == 0 else f"warm_{i - 1}"
                raw = timed(f"unlensed_{label}", unlensed, grid, pt, *z)
                cube = timed(f"lens_{label}", lensed, raw, pt, *z)
            with np.load(out / (mode + "_forward.npz")) as f:
                report["max_abs_split_uK2"] = float(np.max(abs(f["c"] - np.asarray(cube))))
            (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
        del grid


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--host", action="store_true")
    parser.add_argument("--taper", action="store_true", help="Restore physical long wave numbers")
    parser.add_argument("--low", type=int, default=0,
                        help="Use transposed radial interpolation for the first N long waves")
    parser.add_argument("--parts", type=int, default=1, help="Number of independent cache allocations")
    parser.add_argument("--block", type=int, default=32)
    parser.add_argument("--split-forward", action="store_true",
                        help="Time the first radial table and lensing separately")
    parser.add_argument("--forward", action="store_true", help="Also time a primal call")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--stream", action="store_true", help="Rebuild each radial tile on demand")
    parser.add_argument("--skip-native", action="store_true")
    parser.add_argument("--tables", nargs="+", choices=["float64", "float32"], default=["float64"])
    args = parser.parse_args()
    if args.split_forward:
        args.forward = True
    main(args)
