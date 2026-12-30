"""Conditional forward comparison on the physical ABCMB primary replay, with the same Planck code."""

import argparse
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from .disco_planck import initialize, integrate, optics, reference_grid, value_point
from .measure import digest, measured, save, snapshot


def read(folder, abc, i):
    with np.load(folder / f"moving_{i:03d}.npz", allow_pickle=False) as f:
        x = f["rows"]
        return x, value_point(x, np.asarray(abc["calls"][str(i)]["z_reion"])), f["recorded"]


def check(c, parts, recorded):
    if (
        c.shape != (16, 4, 2509)
        or parts.shape != (16, 4)
        or recorded.shape != parts.shape
        or not np.isfinite(c).all()
        or not np.isfinite(parts).all()
        or np.any(c[..., :2])
    ):
        raise ArithmeticError("Invalid DISCO conditional endpoint")
    np.testing.assert_allclose(parts[:, 3], recorded[:, 3], rtol=0, atol=1.0e-8)


def run(args):
    from target import build_target

    log = initialize(args.out, "disco-values")
    spec = json.loads((Path(__file__).parents[2] / "nuisance.json").read_text())
    names, _, _, score, _ = build_target(args.data, spec)
    abc = json.loads((args.abc / "summary.json").read_text())
    n = abc["completed"]
    if n != 72 or abc["batch"] != 16 or abc["names"] != names or abc["lens_reconstruction"]:
        raise ValueError("Expected 36 retained rounds from the 32-chain population")
    data = [read(args.abc, abc, i) for i in range(n)]
    if digest(np.stack([x for x, _, _ in data])) != abc["input_sha256"]:
        raise ValueError("Changed ABCMB parameter rows")
    log.update(
        stream_sha256=abc["stream_sha256"],
        supplied="ABCMB midpoint",
        point_sha256=digest(np.stack([point for _, point, _ in data])),
        completed=0,
    )
    grid = reference_grid(args.out, log, abc, names)

    @jax.jit
    def sources(point):
        return integrate(grid.k_values, grid.a_save, point)[0]

    @jax.jit
    def project_score(g, rows, point, src):
        c = optics(g, point, None, src, None)[0]
        return c, score(rows, c)

    (gpu,) = jax.devices()
    for i, (x, point, recorded) in enumerate(data):
        rows, p = jax.block_until_ready(jax.device_put((x, point)))
        src, ode = measured(sources, p)
        (c, parts), project = measured(project_score, grid, rows, p, src)
        if any(v.devices() != {gpu} for v in jax.tree.leaves((src, c, parts))):
            raise RuntimeError("Non-GPU result")
        if not all(bool(jnp.isfinite(v).all()) for v in jax.tree.leaves(src)):
            raise ArithmeticError("Nonfinite DISCO source")
        del src
        c, parts = np.asarray(c), np.asarray(parts)
        check(c, parts, recorded)
        save(args.out, f"value_{i:03d}", rows=x, point=point, recorded=recorded, c=c, parts=parts)
        log["calls"][str(i)] = dict(
            ode_s=ode,
            project_score_s=project,
            peak_bytes=gpu.memory_stats()["peak_bytes_in_use"],
            c_sha256=digest(c),
            parts_sha256=digest(parts),
        )
        log["completed"] = i + 1
        snapshot(args.out, log)
        print("Conditional DISCO", i + 1, "of", n, ode, project, flush=True)
    log["end"] = time.time()
    snapshot(args.out, log)


def load(out, abc, x, recorded, trace, *, skip=6):
    folder = out / "disco"
    log = json.loads((folder / "summary.json").read_text())
    keys = (
        "batch",
        "completed",
        "device",
        "jax",
        "names",
        "rounds",
        "components",
        "stream_sha256",
        "input_sha256",
        "lens_reconstruction",
    )
    if (
        any(log[k] != abc[k] for k in keys)
        or log["input_sha256"] != digest(x)
        or log["name"] != "disco-values"
        or log["kernel"]["max_step"] is not None
        or log["precision"] != "single"
        or log["supplied"] != "ABCMB midpoint"
        or log["start"] < abc["end"]
        or log["completed"] != len(x)
        or len(log["calls"]) != len(x)
        or not 0 <= skip < len(x)
    ):
        raise ValueError("Incompatible or incomplete DISCO comparison")
    sky, terms, timing, points = [], [], [], []
    for i, y in enumerate(x):
        times = log["calls"][str(i)]
        with np.load(folder / f"value_{i:03d}.npz", allow_pickle=False) as f:
            np.testing.assert_array_equal(f["rows"], y)
            np.testing.assert_array_equal(f["recorded"], recorded[i])
            point = value_point(y, np.asarray(abc["calls"][str(i)]["z_reion"]))
            np.testing.assert_array_equal(f["point"], point)
            points.append(point)
            c, parts = f["c"], f["parts"]
        check(c, parts, recorded[i])
        if digest(c) != times["c_sha256"] or digest(parts) != times["parts_sha256"]:
            raise ValueError("Changed DISCO sky or scores")
        sky.append(c)
        terms.append(parts[:, :3])
        timing.append((times["ode_s"], times["project_score_s"]))
    t = np.asarray(timing)
    if digest(np.stack(points)) != log["point_sha256"] or not np.all(np.isfinite(t) & (t > 0)):
        raise ValueError("Changed DISCO inputs or invalid timing")
    ode, los = t[skip:].mean(axis=0)
    cost = dict(
        ode_s=ode,
        projection_with_score_s=los,
        total_s=ode + los,
        first_ode_s=t[0, 0],
        first_projection_s=t[0, 1],
        warm_calls=len(t) - skip,
        policy="DISCO single with supplied midpoint",
    )
    live = trace[(trace[:, 0] >= log["start"]) & (trace[:, 0] <= log["end"])]
    details = {
        k: log[k]
        for k in (
            "modes",
            "times",
            "ell_nodes",
            "transfer_modes",
            "lmax",
            "ode",
            "supplied",
            "packages",
            "gathers",
            "setup_s",
            "point_sha256",
        )
    }
    details.update(peak_MiB=float(live[:, 1].max()), wall_s=log["end"] - log["start"])
    return np.stack(sky), np.stack(terms), cost, details


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("abc", "data", "out"):
        p.add_argument(name, type=Path)
    run(p.parse_args())
