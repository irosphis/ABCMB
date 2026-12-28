"""Replay saved posterior positions with two direct ABCMB endpoints on CUDA."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np


def collect(folder, path):
    """Copy only the physical input coordinates and the original scores."""
    indices, rows, scores = [], [], []
    for raw in sorted(folder.glob("row_*.npz")):
        with np.load(raw) as f:
            indices.append(int(raw.stem.split("_")[1]))
            rows.append(f["x"])
            scores.append(f["abcmb"][:, :3])
    if not rows or len(set(indices)) != len(indices):
        raise ValueError("Missing or duplicate paired row files")
    np.savez(path, index=np.array(indices), x=np.stack(rows), parts=np.stack(scores))
    print("Collected", len(rows), "batches", hashlib.sha256(path.read_bytes()).hexdigest())


def run(inputs, data, out, rate):
    import jax
    import jax.numpy as jnp

    from common import measured, save, snapshot
    from endpoint import Endpoint
    from research.planck.hmc.operator.device.options import Evolution
    from target import build_target
    from workload import candidates

    if (out/"summary.json").exists():
        raise FileExistsError(out)
    spec = json.loads((Path(__file__).resolve().parents[2]/"nuisance.json").read_text())
    names, _, _, score, _ = build_target(data, spec)
    with np.load(inputs) as f:
        indices, x, original = f["index"], f["x"], f["parts"]
    if x.shape != (len(indices), 4, len(names)) or original.shape != (*x.shape[:2], 3):
        raise ValueError("Expected four chains of full Plik posterior positions")
    if not np.all(np.isfinite(x)) or not np.all(np.diff(indices) > 0):
        raise ValueError("Invalid position archive")
    solver, setup = measured(Endpoint, jnp.asarray(x[0, :2, :6]), rate)
    evolution = Evolution("rodas5p", align_events=True, descending=True,
                          register_factors=True, phase_limit=True)
    methods = candidates(solver, evolution)
    opt = methods["full"]
    report = dict(device=solver.gpu.device_kind, setup_s=setup, rate=rate, parameters=names,
                  input_sha256=hashlib.sha256(inputs.read_bytes()).hexdigest(),
                  optimized=dict(evolution=opt.evolution.options(), projection=opt.projection.options(),
                                 atomic_rates=True), batches=[])
    snapshot(out, report)
    for i, (index, batch, target) in enumerate(zip(indices, x, original, strict=True)):
        v = jax.device_put(batch, solver.gpu)
        result = {"x": batch}
        times = {"round": int(index)}
        for key, model in [("native", solver), ("optimized", opt)]:
            start = time.monotonic()
            c, _, stats, durations = model.compute(v[:, :6])
            parts = jax.block_until_ready(score(v, c))
            if parts.devices() != {solver.gpu}:
                raise RuntimeError("Score on the wrong device")
            times[key] = dict(total_s=time.monotonic()-start, stages_s=durations.tolist(),
                              steps=stats.tolist())
            prefix = "" if key == "native" else "new_"
            result[prefix+"c"] = c
            result[prefix+"parts"] = parts
        times["replay_error"] = float(np.max(abs(np.asarray(result["parts"])[:, :3]-target)))
        save(out, f"row_{index:06d}", **result)
        report["batches"].append(times)
        report["peak_MiB"] = solver.gpu.memory_stats()["peak_bytes_in_use"]/2**20
        snapshot(out, report)
        if i < 2 or (i+1) % 8 == 0 or i+1 == len(x):
            print("Replayed", i+1, "of", len(x), "error", times["replay_error"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    cmds = p.add_subparsers(dest="task", required=True)
    encode = cmds.add_parser("collect")
    encode.add_argument("folder", type=Path)
    encode.add_argument("out", type=Path)
    play = cmds.add_parser("run")
    play.add_argument("inputs", type=Path)
    play.add_argument("out", type=Path)
    play.add_argument("--data", type=Path, required=True)
    play.add_argument("--rate", type=int, default=512)
    args = p.parse_args()
    if args.task == "collect":
        collect(args.folder, args.out)
    else:
        run(args.inputs, args.data, args.out, args.rate)
