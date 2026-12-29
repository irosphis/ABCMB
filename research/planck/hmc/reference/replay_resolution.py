"""Repeat only CLASS at higher precision on the fixed posterior fixture, preserving tau."""

import argparse
import atexit
import hashlib
import json
import multiprocessing as mp
import os
import resource
import time
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path

import numpy as np
from control import LIKES, NAMES, check_model, config, get_model, score_supplied
from forward.class_anchor import REFINEMENT, TIGHT
from verify_saved import normalization

SETTINGS = {"base": {}, "refined": REFINEMENT, "tight": TIGHT}
_worker = None


def configure(data, level):
    settings = config(data)
    settings["theory"]["classy"]["extra_args"].update(SETTINGS[level])
    return settings


def initialize(data, level):
    global _worker
    _worker = get_model(configure(data, level))
    check_model(_worker)
    atexit.register(_worker.close)


def compute(source, level, output):
    with np.load(source, allow_pickle=False) as f:
        x, old, pilot = f["x"], f["cobaya"], f["abcmb"]
    np.testing.assert_allclose(old[:, 3] - normalization(), pilot[:, 3], rtol=0, atol=1e-9)
    skies, scores, costs = [], [], []
    for row in x:
        clock = time.perf_counter()
        post = _worker.logposterior(dict(zip(NAMES, row, strict=True)))
        cl = _worker.provider.get_Cl(ell_factor=False, units="FIRASmuK2")
        c = np.stack([cl[k][:2509] for k in ("tt", "ee", "bb", "te")])
        costs.append(time.perf_counter() - clock)
        parts = np.r_[post.loglikes, sum(post.logpriors)]
        if not np.isfinite(c).all() or not np.isfinite(parts).all() or np.any(c[:, :2]):
            raise ArithmeticError(source.name)
        np.testing.assert_allclose(score_supplied(_worker, row, c), parts[:3], rtol=0, atol=1e-9)
        skies.append(c)
        scores.append(parts)
    scores = np.stack(scores)
    np.testing.assert_allclose(scores[:, 3], old[:, 3], rtol=0, atol=1e-9)
    if level == "base":
        np.testing.assert_allclose(scores, old, rtol=0, atol=1e-9)
        with np.load(source, allow_pickle=False) as f:
            np.testing.assert_allclose(skies, f["c"], rtol=1e-12, atol=1e-10)
    dest = output / source.name
    tmp = dest.with_suffix(".part")
    with tmp.open("wb") as f:
        np.savez(
            f,
            x=x,
            c=np.stack(skies),
            cobaya=scores,
            elapsed=np.array(costs),
            peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        )
    tmp.replace(dest)
    return source.name, sum(costs)


def check_file(source, path, chains):
    with np.load(source, allow_pickle=False) as f, np.load(path, allow_pickle=False) as g:
        np.testing.assert_array_equal(f["x"], g["x"])
        np.testing.assert_allclose(f["cobaya"][:, 3], g["cobaya"][:, 3], rtol=0, atol=1e-9)
        for key, shape in (
            ("c", (chains, 4, 2509)),
            ("x", (chains, 27)),
            ("cobaya", (chains, 4)),
            ("elapsed", (chains,)),
        ):
            if g[key].shape != shape or not np.isfinite(g[key]).all():
                raise ValueError(f"Incomplete {path} {key}")


def write(path, record):
    temp = path.with_suffix(".part")
    temp.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def run(args):
    if any(
        os.environ.get(key) != "1"
        for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "CLIPY_NOJAX")
    ):
        raise RuntimeError("Use the isolated CPU reference environment, one thread per solver")
    base = json.loads((args.control / "config.json").read_text())
    if (
        base["names"] != NAMES
        or base["components"] != list(LIKES)
        or type(base["chains"]) is not int
        or base["chains"] < 2
        or base["theory"] != config(args.data)["theory"]
    ):
        raise ValueError("Reference configuration changed")
    paths = [
        args.control / f"row_{base['first'] + i * base['stride']:06d}.npz"
        for i in range(args.rounds)
    ]
    digest = hashlib.sha256()
    for p in paths:
        with np.load(p, allow_pickle=False) as inputs:
            if inputs["x"].shape != (base["chains"], len(NAMES)):
                raise ValueError(f"Unexpected physical row count in {p}")
        digest.update(p.read_bytes())
    settings = dict(
        level=args.level,
        theory=configure(args.data, args.level)["theory"],
        names=NAMES,
        versions={k: version(k) for k in ("cobaya", "classy", "numpy", "clipy-like")},
        components=list(LIKES),
        first=base["first"],
        stride=base["stride"],
        chains=base["chains"],
        rounds=args.rounds,
        source_sha256=digest.hexdigest(),
    )
    args.out.mkdir(parents=True, exist_ok=True)
    description = args.out / "config.json"
    if description.exists():
        if json.loads(description.read_text()) != settings:
            raise ValueError("Use a new directory for different inputs or settings")
    elif any(args.out.glob("row_*.npz")):
        raise ValueError("Unidentified rows")
    else:
        write(description, settings)
    todo = []
    for p in paths:
        dst = args.out / p.name
        if dst.is_file():
            check_file(p, dst, base["chains"])
        else:
            todo.append(p)
    if not todo:
        print("All reference rows checked")
        return
    start = time.time()
    print(
        "Solving",
        args.level,
        len(todo),
        "groups of",
        base["chains"],
        "workers",
        args.workers,
        flush=True,
    )
    with ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=mp.get_context("spawn"),
        initializer=initialize,
        initargs=(args.data, args.level),
    ) as pool:
        jobs = [pool.submit(compute, p, args.level, args.out) for p in todo]
        for i, (p, j) in enumerate(zip(todo, jobs, strict=True), 1):
            name, t = j.result()
            check_file(p, args.out / p.name, base["chains"])
            if i == 1 or i == len(todo) or i % 4 == 0:
                print(
                    args.level,
                    i,
                    len(todo),
                    name,
                    round(t / base["chains"], 3),
                    round(time.time() - start, 2),
                    flush=True,
                )
    write(
        args.out / f"session_{int(start)}.json",
        dict(start=start, end=time.time(), workers=args.workers, rows=[f.name for f in todo]),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("control", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("level", choices=SETTINGS)
    p.add_argument("out", type=Path)
    p.add_argument("--rounds", type=int, default=96)
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    if args.workers < 1 or args.rounds < 1:
        p.error("Expected a positive number of workers and rounds")
    run(args)
