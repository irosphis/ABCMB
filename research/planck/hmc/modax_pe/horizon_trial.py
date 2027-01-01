"""Compare changing the angular hierarchy with a restart at the same fixed time."""

import argparse
from dataclasses import asdict, replace
from itertools import combinations, permutations
import json
from pathlib import Path
import time

import jax
import numpy as np

from . import band_force as base, evolution, horizon, packed_trial, pipeline, step_limit
from .measure import begin, digest, measured, save, snapshot
from .warp_cost import verify

ARMS = ("original", "restart", "short")
ORDERS = tuple(permutations(ARMS))


def order(i):
    """With six groups every method occupies every timing rank twice."""
    return ORDERS[i] + ORDERS[i][::-1]


def summary(records):
    if set(records) != {str(i) for i in range(6)}:
        raise ValueError("Expected all six groups of eight")
    for i in range(6):
        if tuple(records[str(i)]["order"]) != order(i):
            raise ValueError("Unexpected visit order")
    costs = {}
    for key in ("evolution_s", "observation_s"):
        table = np.array([[records[str(i)][key][label] for label in ARMS] for i in range(6)])
        if table.shape != (6, 3, 2) or not np.all(np.isfinite(table) & (table > 0)):
            raise ValueError("Missing synchronized timings")
        costs[key] = table.mean(-1)
    result = {}
    for key, table in {**costs, "device_s": sum(costs.values())}.items():
        means = table.mean(0)
        result[key] = dict(
            means=dict(zip(ARMS, means.tolist(), strict=True)),
            original_over_short=float(means[0] / means[2]),
            restart_over_short=float(means[1] / means[2]),
            paired_original_over_short=(table[:, 0] / table[:, 2]).tolist(),
        )
    return result


def baseline_checks(out):
    a, b = [
        json.loads((out / f"compile_{label}.json").read_text()) for label in ("together", "horizon")
    ]
    if a["variant"] != "together" or b["variant"] != "horizon" or a["kernel"] != b["kernel"]:
        raise ValueError("Mismatched horizon specialization")
    if (
        [d["phase"] for d in a["images"]] != [0, 2, 3]
        or len(b["images"]) != 1
        or b["images"][0]["phase"] != "horizon"
    ):
        raise ValueError("Unexpected prebuilt phase layout")
    if [a["images"][0]["states"], b["images"][0]["states"]] != [100, 46]:
        raise ValueError("Expected the 100-state and 46-state systems")
    return {m["variant"]: [d["sha256"] for d in m["images"]] for m in (a, b)}


def run(positions, data, out):
    import modax
    from projection import compact_response
    from score import make_force, pullback
    from target import build_target
    from . import source_response

    modax.set_precision("single")
    log = begin(out, "horizon", ["modax-solvers", "numba-enzyme-cuda", "clipy-like"])
    kernel = step_limit.describe()
    opts = base.options(kernel, passive_tau=True)
    spec = json.loads((Path(__file__).parents[2] / "nuisance.json").read_text())
    names, _, scales, score, _ = build_target(data, spec)
    force = make_force(score)
    ids, x, recorded = base.selected_batches(positions, names, base.SIZE)
    if x.shape != (6, 8, 27) or digest(x) != base.MATCHED:
        raise ValueError("Use the matched 48 rows")
    log.update(
        names=names,
        scales=scales.tolist(),
        input_sha256=digest(x),
        batch=base.N,
        kernel=kernel,
        options=asdict(opts),
        rounds=ids.tolist(),
        components=["Plik", "Commander", "SimAll", "prior"],
        smooth_terms=[0, 1, 3],
        controller="weighted_response",
        lens_reconstruction=False,
        response_optics="sources",
        phase_scale=horizon.PHASE_SCALE,
        latest_match=horizon.LATEST,
        binaries=baseline_checks(out.parent),
    )
    solver, cpu, prep, original, _, geometry, _ = base.build_physics(x[0, :, :6], opts, out, log)
    grid = np.asarray(solver.model.PE.k_axis_perturbations)
    ss, device = solver.model.SS, solver.gpu
    optical = compact_response.operator(ss, log["common"], packed=True)
    projection = source_response.projection(solver.model, optical, base.N)
    methods = {"original": original}
    for name in ("restart", "short"):
        methods[name] = jax.jit(
            evolution.solve(
                grid, base.N, replace(opts, horizon=name), controller="weighted_response"
            )
        )

    @jax.jit
    def observe(rows, h, t, bg, geometry, cuts):
        c, jac = projection(h, t, bg, geometry, cuts)
        parts, gx, gc = force(rows, c)
        return c, parts, pullback(gx, gc, jac), jac

    def encode(host):
        p, bg = jax.block_until_ready(prep(jax.device_put(host, device)))
        distance, _ = pipeline.geometry(ss, bg[0], p[-1])
        ratio = np.asarray(distance[:, 0] / geometry[0].chi[0])
        if (
            not np.isfinite(ratio).all()
            or np.max(abs(ratio - 1)) > log["common"]["schedule"]["margin"]
        ):
            raise ArithmeticError("Outside optical support")
        return p, bg

    def evaluate(name, rows, p, bg):
        (history, stats, work), ode = measured(methods[name], *p)
        if history.devices() != {device} or history.shape != (5, 8, 164, 500, 25):
            raise ValueError("Unexpected response history")
        sky, post = measured(observe, rows, history, p[-1], bg, geometry, p[2])
        if any(a.devices() != {device} for a in sky):
            raise ValueError("Optical result left the GPU")
        result = dict(
            zip(
                ("c", "parts", "grad", "jac", "stats", "work"),
                jax.device_get((*sky, stats, work)),
                strict=True,
            )
        )
        base.validate(*[result[k] for k in ("c", "parts", "grad", "stats")])
        verify(result["stats"], result["work"], 500)
        if not np.isfinite(result["jac"]).all():
            raise ArithmeticError("Invalid spectral derivative")
        return result, ode, post

    def prepare(rows):
        return cpu(rows[:, :6])

    def consume(rows, host):
        index = len(log["calls"])
        p, bg = encode(host)
        gpu = jax.device_put(rows, device)
        if not index:
            log["first_s"] = {}
            for arm in ARMS:
                _, ode, post = evaluate(arm, gpu, p, bg)
                log["first_s"][arm] = dict(evolution=ode, observation=post)
                snapshot(out, log)
                print("Warmup", arm, ode, post, flush=True)
        timing = {a: [] for a in ARMS}
        scoring = {a: [] for a in ARMS}
        samples = {}
        for arm in order(index):
            value, ode, post = evaluate(arm, gpu, p, bg)
            if arm in samples:
                for field in value:
                    np.testing.assert_array_equal(value[field], samples[arm][field])
            else:
                samples[arm] = value
                save(out, f"{arm}_{index:03d}", rows=rows, recorded=recorded[index], **value)
            timing[arm].append(ode)
            scoring[arm].append(post)
        checks = {
            f"{a}_to_{b}": packed_trial.compare(samples[a], samples[b], scales)
            for a, b in combinations(ARMS, 2)
        }
        log["calls"][str(index)] = dict(
            order=order(index),
            evolution_s=timing,
            observation_s=scoring,
            checks=checks,
            peak_bytes=device.memory_stats()["peak_bytes_in_use"],
        )
        snapshot(out, log)
        print(
            "Horizon", index, timing, checks["original_to_short"]["cosmology_relative"], flush=True
        )
        return np.stack([samples[a]["grad"][0, :6] for a in ARMS]), dict(
            evolution_s=sum(map(sum, timing.values()))
        )

    gradients, log["queue"] = pipeline.stream(x, prepare, consume, overlap=True)
    log["physical_end"] = time.time()
    log["comparison"] = summary(log["calls"])
    log["finite_differences"] = []
    for radius in base.STEPS:
        paired = {a: [] for a in ARMS}
        for rows in base.pairs(x[0, 0], scales, radius):
            p, bg = encode(prepare(rows))
            gpu = jax.device_put(rows, device)
            for arm in ARMS:
                value, _, _ = evaluate(arm, gpu, p, bg)
                paired[arm].append(value["parts"])
        records = {}
        for j, arm in enumerate(ARMS):
            varied = np.concatenate(paired[arm])
            plus, minus = varied[:12:2], varied[1:12:2]
            exact = gradients[0][j] * scales[:6]
            fd = base.difference(plus, minus, radius)
            records[arm] = dict(
                analytic=exact.tolist(),
                numerical=fd.tolist(),
                relative=base.relative(exact, fd),
                simall_changes=int(np.count_nonzero(plus[:, 2] != minus[:, 2])),
            )
        save(
            out,
            f"secants_{len(log['finite_differences']):03d}",
            radius=radius,
            **{a: np.concatenate(paired[a]) for a in ARMS},
        )
        log["finite_differences"].append(dict(radius=radius, arms=records))
        snapshot(out, log)
    log["end"] = time.time()
    snapshot(out, log)
    print(json.dumps(log["comparison"]), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("positions", "data", "out"):
        cli.add_argument(key, type=Path)
    args = cli.parse_args()
    run(args.positions, args.data, args.out)
