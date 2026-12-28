"""Generate the two physical seed inputs or benchmark the GPU evolution in isolation."""

import argparse
import json
from pathlib import Path
import time

import numpy as np

HERE = Path(__file__).resolve().parent
NAMES = ("table", "start", "cut", "initial", "saves")


def specialize(pe, grid, root, warp=False):
    from research.planck.hmc.operator.device.source import kernel_source
    for kind, directions, fixed in (("early", 0, True), ("forward", 0, False), ("dual", 4, False)):
        (root/f"{kind}.cu").write_text(kernel_source(pe, grid, directions, fixed=fixed, warp=warp))


def prepare(root, rate, warp=False):
    import jax
    import jax.numpy as jnp
    from abcmb.utils.batching import jvp_stage
    from boltzmann import prepare as model, stages
    from research.planck.hmc.operator.device.coefficients import Grid, prepare_inputs
    rows = jnp.asarray(json.loads((HERE.parents[1]/"stage/points.json").read_text())["seed_x"])[:, :6]
    m = model(rows, grid="sparse", indexed_saves=True, implicit_jvp="shared",
              compact_history=True, row_major=True)
    grid = Grid(rate)
    root.mkdir(parents=True, exist_ok=True)
    specialize(m.PE, grid, root, warp)
    _, (background, _, _) = stages(m)
    z, dz, _ = background(rows, True)

    def pack(bg, params):
        return jax.vmap(lambda b, p: prepare_inputs(m.PE, grid, b, p))(bg, params)

    a, d = jax.device_get(jax.jit(lambda z, dz: jvp_stage(pack, z, dz))(z, dz))
    out = {key: np.concatenate((value[None], tangent))
           for key, value, tangent in zip(NAMES, a, d, strict=True)}
    np.savez_compressed(root/"tangents.npz", k=np.asarray(m.PE.k_axis_perturbations), **out)


def job(root, out, repeats, compare=False):
    import cupy as cp

    out.mkdir(parents=True, exist_ok=True)
    report = {"gpu": cp.cuda.runtime.getDeviceProperties(0)["name"].decode(), "cupy": cp.__version__}
    stream = cp.cuda.get_current_stream()
    with np.load(root/"tangents.npz") as data:
        arrays = {name: np.ascontiguousarray(data[name]) for name in (*NAMES, "k")}
    assert all(v.dtype == np.float64 and np.isfinite(v).all() for v in arrays.values())
    nc, batch, width = arrays["start"].shape
    rows, saves = arrays["table"].shape[2], arrays["saves"].shape[-1]
    assert (nc, batch, width, saves) == (5, 2, 200, 500)
    assert arrays["initial"].shape == (nc, batch, width, 103)
    assert arrays["cut"].shape == (nc, batch, width) and np.all(arrays["cut"][1:] == 0.)
    assert arrays["saves"].shape == (nc, batch, saves)
    assert arrays["table"].shape == (nc, batch, rows, 64)
    report["input_bytes"] = sum(x.nbytes for x in arrays.values())
    report["knots"] = rows
    args = tuple(cp.asarray(arrays[name]) for name in (*NAMES, "k"))
    results = {}

    def run(kind):
        name = kind.removeprefix("control_")
        fixed = name == "early"
        cols = nc if name == "dual" else 1
        samples = 12 if fixed else saves
        shape = (cols, batch, width, samples, 103 if fixed else 25)
        src = (root/f"{name}.cu").read_text()
        if name != kind:
            if "constexpr int WARP = 1;" not in src:
                raise ValueError("Prepare the inputs with --warp before using --compare")
            src = src.replace("constexpr int WARP = 1;", "constexpr int WARP = 0;")
        kernel = cp.RawKernel(src, "evolve", options=("--std=c++17",))
        dest = cp.empty(shape, dtype=cp.float64)
        stats = cp.empty((batch, width, 4), dtype=cp.int32)
        config = (*args, dest, stats, np.int32(width), np.int32(rows), np.int32(samples))

        def launch():
            stream.synchronize()
            start = time.perf_counter()
            kernel((batch*width,), (128,), config)
            stream.synchronize()
            return time.perf_counter()-start

        first = launch()
        details = cp.asnumpy(stats)
        np.save(out/f"{kind}_stats.npy", details)
        error = details[:, :, 0] != 0
        if np.any(error):
            raise ArithmeticError((kind, int(error.sum()), details[error][:10].tolist()))
        assert np.isfinite(cp.asnumpy(cp.max(cp.abs(dest)))).all()
        assert np.all(details[:, :, 3] == samples)
        results[kind] = dest
        values = dict(first_s=first, warm_s=[], registers=kernel.num_regs,
                      local_bytes=kernel.local_size_bytes, shared_bytes=kernel.shared_size_bytes,
                      trials=int(details[:, :, 1].sum()), rejects=int(details[:, :, 2].sum()),
                      max_trials=int(details[:, :, 1].max()))
        report[kind] = values
        print(kind, values, flush=True)
        return launch

    order = (("early", "control_forward", "forward", "dual", "control_dual")
             if compare else ("early", "forward", "dual"))
    launches = {name: run(name) for name in order}
    report["primal_shift"] = float(cp.max(abs(results["dual"][0]-results["forward"][0])))
    for i in range(repeats+1):
        for key in reversed(launches) if i % 2 else launches:
            elapsed = launches[key]()
            if i:
                report[key]["warm_s"].append(elapsed)
        (out/"summary.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
        print(i, [round(report[key]["warm_s"][-1], 5) for key in launches] if i else [], flush=True)
    # Keep individual files small enough for transfer from a disposable runtime.
    np.save(out/"early.npy", cp.asnumpy(results["early"][0, :, :, -1]))
    for kind in ("forward", "dual"):
        for i, idx in enumerate(np.arange(width).reshape(10, -1).T):
            with (out/f"{kind}{i}.part").open("wb") as handle:
                np.save(handle, cp.asnumpy(results[kind][:, :, idx]))
            (out/f"{kind}{i}.part").replace(out/f"{kind}{i}.npy")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path)
    parser.add_argument("--rate", type=int, default=512)
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--out", type=Path, help="Run the generated trusted case on CUDA")
    parser.add_argument("--warp", action="store_true", help="Prepare warp-local reductions")
    parser.add_argument("--compare", action="store_true", help="Alternate warp and reference layouts")
    opts = parser.parse_args()
    if opts.out is None:
        prepare(opts.case, opts.rate, opts.warp)
    else:
        job(opts.case, opts.out, opts.repeats, opts.compare)
