"""CLASS on retained, post-foreground states of an opt-in ABCMB optical run.

Same first-in-block rule as paired_stream, with a separate mixed-precision
contract. Run this program in the CPU reference environment.
"""

import argparse
import atexit
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
from importlib.metadata import version
import json
import multiprocessing as mp
from pathlib import Path
import time

import numpy as np

from control import check_model, get_model
from reference.paired_stream import NAMES, describe, evaluate, retained
from reference.replay_resolution import SETTINGS, configure

_model = None


def design(meta):
    if meta.get("live_band"):
        from reference.paired_stream import live_rounds

        return live_rounds(meta)
    grid = meta["common_grid"]
    profile = grid["projection_profile"]
    if (
        meta["name"] != "modax"
        or meta["names"] != NAMES
        or meta["components"] != ["Plik", "Commander", "SimAll", "prior"]
        or meta["endpoint_lowE"] != "SimAll table"
        or meta["lens_reconstruction"]
        or not meta["diagnostic_precision"]
        or meta["ode_precision"] != "sss"
        or meta["phase_precision"] != "sss"
        or meta["foreground"] != 512
        or meta["integrator"] != "split"
        or meta["completed"] != 384
        or meta["block"] != 8
        or meta["blocks"] != 48
        or meta["chains"] != 32
        or meta["warm_frame"]["rounds"] != 64
        or profile["name"] not in ("compact", "disco")
        or profile["angular"]["wigner_dtype"] != "float32"
        or profile["angular"]["lmax"] != 3400
        or len(profile["weights_sha256"]) != 64
    ):
        raise ValueError("Expected a full mixed-precision ABCMB optical chain")
    return range(meta["blocks"] // 4, meta["blocks"])


def initialize(data, level):
    global _model
    _model = get_model(configure(data, level))
    check_model(_model)
    atexit.register(_model.close)


def measure(source, out, index, chains, stride):
    r = index * stride + 1
    path = out / f"row_{r:06}.npz"
    x, abc, c = retained(source, index, chains)
    if path.exists():
        with np.load(path, allow_pickle=False) as f:
            for k, v in (("x", x), ("abcmb", abc), ("sky", c)):
                np.testing.assert_array_equal(f[k], v)
            if f["cobaya"].shape != abc.shape or f["c"].shape != c.shape:
                raise ValueError("Invalid previous CLASS record")
        return r, 0.0
    result = evaluate(_model, x, abc, c)
    tmp = path.with_suffix(".part")
    with tmp.open("wb") as stream:
        np.savez(stream, **result)
    tmp.replace(path)
    return r, float(sum(result["elapsed"]))


def run(source, data, out, level, workers):
    if workers < 1:
        raise ValueError("Need at least one CLASS process")
    meta = json.loads((source / "summary.json").read_text())
    blocks = design(meta)
    settings = configure(data, level)
    desc = dict(
        names=NAMES,
        first=blocks.start * meta["block"] + 1,
        stride=meta["block"],
        theory=settings["theory"],
        components=list(settings["likelihood"]),
        level=level,
        chains=meta["chains"],
        seed=meta["seed"],
        integrator=meta.get("integrator", "verlet"),
        profile=meta["live_band"]["physical"]
        if meta.get("live_band")
        else meta["common_grid"]["projection_profile"],
        stream_sha256=meta["stream_sha256"],
        source_sha256=hashlib.sha256((source / "summary.json").read_bytes()).hexdigest(),
        versions={p: version(p) for p in ("classy", "cobaya", "clipy-like")},
    )
    if meta.get("live_band"):
        from reference.paired_stream import live_label

        label = live_label(meta["live_band"])
        if label != "ABCMB-modax-direct-band164":
            desc["live_source"] = label
    out.mkdir(exist_ok=True, parents=True)
    config = out / "config.json"
    if config.exists() and json.loads(config.read_text()) != desc:
        raise ValueError("Do not mix different theories or chains")
    config.write_text(json.dumps(desc, indent=2, allow_nan=False) + "\n")
    start = time.perf_counter()
    with ProcessPoolExecutor(
        workers, mp_context=mp.get_context("spawn"), initializer=initialize, initargs=(data, level)
    ) as pool:
        futures = [
            pool.submit(measure, source, out, i, meta["chains"], meta["block"]) for i in blocks
        ]
        for done, f in enumerate(as_completed(futures), start=1):
            r, cost = f.result()
            print(
                "Round",
                r,
                "rows",
                done * meta["chains"],
                "CLASS seconds",
                round(cost, 3),
                flush=True,
            )
    summary = describe(out)
    if summary["used_per_chain"] != len(blocks):
        raise ValueError("Incomplete reference output")
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print("Session seconds", time.perf_counter() - start, "centered RMS", summary["centered_rms"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "data", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--level", choices=tuple(SETTINGS), default="base")
    p.add_argument("--workers", type=int, default=3)
    run(**vars(p.parse_args()))
