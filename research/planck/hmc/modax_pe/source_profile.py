"""Measure the output of the perturbation solve with the same waves and projection."""

import time
from dataclasses import replace

import jax
import numpy as np

from . import pipeline, source_tiles
from .evolution import solve
from .measure import measured, save, snapshot


def allocation(exe):
    usage = exe.memory_analysis()
    keys = (
        "argument_size_in_bytes",
        "temp_size_in_bytes",
        "output_size_in_bytes",
        "alias_size_in_bytes",
    )
    return {key: int(getattr(usage, key)) for key in keys}


def compare(
    folder,
    log,
    rows,
    recorded,
    config,
    pe,
    ss,
    prepare,
    static,
    width,
    sky,
    project,
    target,
    check,
    secant,
    count,
):
    """Time both sides of the boundary so moving the decoder cannot hide work."""
    opts = replace(config, wave_tiles=count, save_windows=())
    k = np.asarray(pe.k_axis_perturbations)
    normal = solve(k, 8, opts)
    reduced, decoder = source_tiles.build(pe, ss, 8, opts)
    full = jax.jit(lambda arrays, bg: normal(*arrays))
    short = jax.jit(lambda arrays, bg: reduced(*arrays, *bg[:2]))
    fused = pipeline.projection(decoder, project, width)
    variants = dict(moments=(full, sky), sources=(short, fused))
    trace = log["source_tiles"] = dict(tiles=count, start=time.time(), cold={}, runs=[])
    if len(rows) < 6:
        raise ValueError("Need at least six physical batches")

    def evaluate(key, inputs, bg, cold):
        impl, projector = variants[key]
        (h, status, work), seconds = measured(impl, inputs, bg)
        args = (h, inputs[-1], bg, static)
        (c, jac), optics = measured(projector, *args)
        clock = dict(
            evolution_s=seconds,
            projection_s=optics,
            total_s=seconds + optics,
            bytes=h.nbytes,
            fields=h.shape[-1],
        )
        if cold:
            clock.update(
                evolution=allocation(impl.lower(inputs, bg).compile()),
                projection=allocation(projector.lower(*args).compile()),
            )
        return dict(c=c, jac=jac, stats=status, work=work), clock

    for i, y in enumerate(rows[:6]):
        inputs, bg = jax.block_until_ready(prepare(y))
        if i == 0:
            for key in variants:
                _, trace["cold"][key] = evaluate(key, inputs, bg, True)
            del _
        at = {}
        results = {}
        for key in tuple(variants) if i % 2 == 0 else tuple(reversed(variants)):
            result, at[key] = evaluate(key, inputs, bg, False)
            c, jac = result["c"], result["jac"]
            parts, grad = target(y, c, jac)
            result.update(parts=parts, grad=grad)
            check(result)
            result["secant"] = secant(y, c, jac)
            results[key] = {k: np.asarray(v) for k, v in result.items()}
            save(
                folder,
                f"emit_{key}_{i:03d}",
                rows=y,
                recorded=recorded[i],
                **{k: v for k, v in results[key].items() if k != "jac"},
            )
        a, b = results.values()
        for field in ("stats", "work"):
            np.testing.assert_array_equal(a[field], b[field])
        residual = results["sources"]["jac"] - results["moments"]["jac"]

        def norm(v):
            return np.linalg.norm(v, axis=(2, 3))

        at["max_jvp_relative"] = float(
            np.max(norm(residual) / np.maximum(norm(results["moments"]["jac"]), 1.0e-24))
        )
        trace["runs"].append(at)
        snapshot(folder, log)
        print(
            "Tile sources",
            i + 1,
            {key: round(at[key]["total_s"], 5) for key in variants},
            flush=True,
        )
    trace["end"] = time.time()


def summarize(folder, log, signals, records, scales):
    trace = log["source_tiles"]
    info = dict(
        tiles=trace["tiles"], max_jvp_relative=max(r["max_jvp_relative"] for r in trace["runs"])
    )
    series = {}
    for key, n in (("moments", 25), ("sources", 5)):
        data = [row[key] for row in trace["runs"]]
        if len(data) != 6 or any(row["fields"] != n for row in data):
            raise ValueError("Incomplete tile outputs")
        info[key] = dict(
            seconds={
                s: float(np.mean([r[s] for r in data]))
                for s in ("evolution_s", "projection_s", "total_s")
            },
            bytes=data[0]["bytes"],
            cold=trace["cold"][key],
        )
        series[key] = records(
            folder,
            [f"emit_{key}_{i:03d}" for i in range(6)],
            ["rows", "c", "parts", "recorded", "grad", "secant", "stats", "work"],
        )
    a, b = series.values()
    np.testing.assert_array_equal(a["work"], b["work"])
    np.testing.assert_array_equal(a["stats"], b["stats"])
    info["agreement"] = signals(a, b, scales, log["names"])
    return info
