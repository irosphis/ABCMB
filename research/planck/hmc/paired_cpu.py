"""CPU comparison of both JVP rules on the same reduced physical grid."""

import argparse
from pathlib import Path
import json
import time

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from boltzmann import prepare, stages
from target import CENTER, COSMO_SCALE


def run(out, mode=True, paired_saves=False):
    out.mkdir(exist_ok=False, parents=True)
    assert jax.default_backend() == "cpu" and jax.config.x64_enabled
    rows = jnp.asarray(CENTER + np.array([[-0.45], [0.45]]) * COSMO_SCALE)
    model = prepare(rows, coarse=True, implicit_jvp=mode)
    print("Perturbation implicit_jvp", model.PE.specs["implicit_jvp"], flush=True)
    if paired_saves:
        def variant(enabled):
            specs = {**model.PE.specs, "indexed_saves": enabled}
            return eqx.tree_at(lambda m: m.PE.specs, model, specs)

        baseline, model = variant(False), variant(True)
    else:
        specs = {**model.PE.specs, "implicit_jvp": False}
        baseline = eqx.tree_at(lambda m: m.PE.specs, model, specs)
    _, (bg, new, project) = stages(model)
    _, (_, old, _) = stages(baseline)
    z, dz, dp = jax.block_until_ready(bg(rows, True))
    timings = {"implicit": [], "original": []}
    print("prepared", len(model.PE.k_axis_perturbations), flush=True)
    for key in ("implicit", "original", "original", "implicit", "implicit", "original"):
        fn = new if key == "implicit" else old
        start = time.perf_counter()
        pt, dpt = jax.block_until_ready(fn(z, dz))
        elapsed = time.perf_counter() - start
        timings[key].append(elapsed)
        print(key, elapsed, flush=True)
        if len(timings[key]) == 1:
            c, dc = jax.device_get(project(z, dz, dp, pt, dpt))
            assert np.isfinite(c).all() and np.isfinite(dc).all()
            np.savez(out / f"{key}.npz", x=rows, c=c, jac=dc)
    with np.load(out / "implicit.npz") as a, np.load(out / "original.npz") as b:
        np.testing.assert_array_equal(a["x"], b["x"])

        def error(key):
            return np.linalg.norm(a[key] - b[key], axis=-1) / np.linalg.norm(b[key], axis=-1)

        result = dict(
            mode=mode,
            paired_saves=paired_saves,
            times_including_first=timings,
            speedup=np.mean(timings["original"][1:]) / np.mean(timings["implicit"][1:]),
            relative_spectra=error("c").tolist(),
            relative_jacobian=error("jac").tolist(),
        )
        print(result["speedup"], np.max(error("c")), np.max(error("jac")), flush=True)
        (out / "cpu.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--mode", choices=("banded", "packed"))
    parser.add_argument(
        "--paired-saves", action="store_true",
        help="Keep the implicit JVP fixed and compare indexed saves with ForwardMode",
    )
    args = parser.parse_args()
    run(args.out, args.mode or True, args.paired_saves)
