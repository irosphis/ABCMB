"""Compare two banded forward Jacobians on identical ABCMB transfer histories.

Use a clean directory and the standard single-precision selected-save
overlay of band_force. Read the paired optical timings separately from
the physical solve and compilation costs.
"""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time

import jax
import numpy as np

from . import band_force as base, pipeline
from .measure import begin, digest, measured, save, snapshot

NAMES = ("standard", "packed")


def compare(left, right, scales):
    """Report component discrepancies, including TE without division at its zeros."""
    a, b = left["c"], right["c"]
    ga, gb = (d["grad"] * scales for d in (left, right))
    ja, jb = (d["jac"] for d in (left, right))
    if ja.shape != (6, *a.shape) or ja.shape != jb.shape or a.shape != b.shape:
        raise ValueError("Expected six columns with one spectrum per row")
    if not np.isfinite(ja).all() or not np.isfinite(jb).all():
        raise ValueError("Nonfinite spectral response")
    ell = np.arange(a.shape[-1])
    factor = ell * (ell + 1) / (2.0 * np.pi)
    residual = right["parts"] - left["parts"]
    return dict(
        sky_max_abs_dl=np.abs((b - a) * factor).max(axis=(0, 2)).tolist(),
        jacobian_relative=[base.relative(x * factor, y * factor) for x, y in zip(ja, jb)],
        component_max_abs=np.abs(residual).max(axis=0).tolist(),
        simall_changes=int(np.count_nonzero(residual[:, 2])),
        force_scaled_max_abs=np.abs(ga - gb).max(axis=0).tolist(),
        cosmology_relative=base.relative(ga[:, :6], gb[:, :6]),
        nuisance_relative=base.relative(ga[:, 6:], gb[:, 6:]),
    )


def order(index, arms=NAMES):
    if arms not in (NAMES, ("packed", "sources")):
        raise ValueError("Unknown paired optical methods")
    pair = arms if index % 2 == 0 else arms[::-1]
    return pair + pair[::-1]


def summary(records, arms=NAMES):
    """Aggregate paired warm calls 3 to 6, excluding both setup groups."""
    if len(records) != base.SIZE:
        raise ValueError("Need all six groups")
    groups = [records[str(i)] for i in range(base.SIZE)]
    for i, item in enumerate(groups):
        if tuple(item["order"]) != order(i, arms):
            raise ValueError("Missing paired control")
    dt = np.array([[r["timings_s"][key] for key in arms] for r in groups])
    ode = np.array([r["evolution_s"] for r in groups[2:]])
    if (
        dt.shape != (6, 2, 2)
        or not np.all(np.isfinite(dt) & (dt > 0))
        or not np.all(np.isfinite(ode) & (ode > 0))
    ):
        raise ValueError("Bad timing samples")
    a, b = dt[2:].mean(-1).T
    return dict(
        **{f"{arms[0]}_s": float(a.mean()), f"{arms[1]}_s": float(b.mean())},
        paired_ratios=(a / b).tolist(),
        ratio_of_means=float(a.mean() / b.mean()),
        mean_ode_s=float(ode.mean()),
        ode_plus_projection_ratio=float(np.mean(ode + a) / np.mean(ode + b)),
        max_jacobian_relative=np.max(
            [r["checks"]["jacobian_relative"] for r in groups], axis=0
        ).tolist(),
        max_force_relative=max(r["checks"]["cosmology_relative"] for r in groups),
        changed_lowe=sum(r["checks"]["simall_changes"] for r in groups),
    )


def run(args):
    import modax
    from projection import compact_response
    from score import make_force, pullback
    from target import build_target
    from . import step_limit

    modax.set_precision("single")
    arms = ("packed", "sources") if args.sources else NAMES
    trial = "reduced-sources" if args.sources else "packed-columns"
    log = begin(args.out, trial, ["modax-solvers", "numba-enzyme-cuda", "clipy-like"])
    kernel = step_limit.describe()
    if kernel.get("shared_steps") or kernel.get("lane_saves"):
        raise ValueError("Use the anchored four-direction version of the selected-save overlay")
    opts = base.options(kernel, passive_tau=True)
    spec = json.loads((Path(__file__).parents[2] / "nuisance.json").read_text())
    names, _, scales, score, _ = build_target(args.data, spec)
    force = make_force(score)
    ids, x, recorded = base.selected_batches(args.positions, names, base.SIZE)
    if x.shape != (base.SIZE, base.N, 27) or digest(x) != base.MATCHED:
        raise ValueError("Use the matched 48 positions")
    log.update(
        names=names, scales=scales.tolist(), input_sha256=digest(x),
        batch=base.N, kernel=kernel, options=asdict(opts), rounds=ids.tolist(),
        components=["Plik", "Commander", "SimAll", "prior"],
        lens_reconstruction=False, smooth_terms=[0, 1, 3], reference=base.FIDUCIAL,
        controller="weighted_response", atomic_rates=True,
    )
    solver, cpu, prep, evolve, standard, geometry, decode = base.build_physics(
        x[0, :, :6], opts, args.out, log
    )
    ss, device = solver.model.SS, solver.gpu
    optical = compact_response.operator(ss, log["common"], packed=True)
    projects = {"standard": standard, "packed": pipeline.projection(decode, optical, base.N)}
    if args.sources:
        from . import source_response

        projects["sources"] = source_response.projection(solver.model, optical, base.N)

    def build(name):
        project = projects[name]

        @jax.jit
        def evaluate(rows, h, times, bg, data, *extra):
            c, jac = project(h, times, bg, data, *(extra if name == "sources" else ()))
            parts, gx, gc = force(rows, c)
            return c, parts, pullback(gx, gc, jac), jac

        return evaluate

    methods = {key: build(key) for key in arms}
    snapshot(args.out, log)

    def prepare(rows):
        return cpu(rows[:, :6])

    def physical(host):
        payload, bg = jax.block_until_ready(prep(jax.device_put(host, device)))
        (h, flags, work), ode = measured(evolve, *payload)
        if h.shape != (5, base.N, 164, 500, 25) or flags.devices() != {device}:
            raise ValueError("Unexpected measurement layout")
        sep, _ = pipeline.geometry(ss, bg[0], payload[-1])
        ratio = np.asarray(sep[:, 0] / geometry[0].chi[0])
        margin = log["common"]["schedule"]["margin"]
        if not np.isfinite(ratio).all() or np.max(abs(ratio - 1)) > margin:
            raise ArithmeticError("Outside the fixed optical support")
        extra = (payload[2],) if args.sources else ()
        return (h, payload[-1], bg, geometry, *extra), flags, work, ode

    def consume(rows, host):
        index = len(log["calls"])
        inp, flags, work, ode = physical(host)
        args_gpu = (jax.device_put(rows, device), *inp)
        timing = {name: [] for name in arms}
        data = {}
        for name in order(index, arms):
            out, elapsed = measured(methods[name], *args_gpu)
            if any(a.devices() != {device} for a in out):
                raise ValueError("Optical comparison left the GPU")
            timing[name].append(elapsed)
            current = dict(zip(("c", "parts", "grad", "jac"), jax.device_get(out), strict=True))
            base.validate(current["c"], current["parts"], current["grad"], np.asarray(flags))
            if name in data:
                for key in current:
                    np.testing.assert_array_equal(current[key], data[name][key])
            else:
                data[name] = current
                if index == 0:
                    memory = methods[name].lower(*args_gpu).compile().memory_analysis()
                    log.setdefault("memory_bytes", {})[name] = {
                        k: getattr(memory, k + "_size_in_bytes")
                        for k in ("argument", "output", "temp", "alias")
                    }
                    print("First call", name, elapsed, flush=True)
        check = compare(data[arms[0]], data[arms[1]], scales)
        for name in arms:
            save(
                args.out, f"{name}_{index:03d}", rows=rows, recorded=recorded[index],
                stats=flags, work=work, **data[name],
            )
        log["calls"][str(index)] = dict(
            order=order(index, arms), timings_s=timing, evolution_s=ode, checks=check,
            peak_bytes=device.memory_stats()["peak_bytes_in_use"],
        )
        snapshot(args.out, log)
        print("Matched optical calls", index, timing, check["cosmology_relative"], flush=True)
        return data[arms[1]]["grad"][0], dict(evolution_s=ode)

    gradients, log["queue"] = pipeline.stream(x, prepare, consume, overlap=True)
    log["physical_end"] = time.time()
    log["comparison"] = summary(log["calls"], arms)
    snapshot(args.out, log)
    # Perturb the cosmology and solve again, with identical likelihood and prior.
    # An integer SimAll table remains in the score and outside the smooth test.
    analytic = gradients[0][:6] * scales[:6]
    log["finite_differences"] = []
    for radius in base.STEPS:
        results = []
        for rows in base.pairs(x[0, 0], scales, radius):
            inputs, flags, _, _ = physical(prepare(rows))
            outputs = methods[arms[1]](jax.device_put(rows, device), *inputs)
            c, parts, g, _ = jax.device_get(outputs)
            base.validate(c, parts, g, np.asarray(flags))
            results.append(parts)
        varied = np.concatenate(results)
        plus, minus = varied[:12:2], varied[1:12:2]
        fd = base.difference(plus, minus, radius)
        log["finite_differences"].append(dict(
            radius=radius, analytic=analytic.tolist(), numerical=fd.tolist(),
            relative=base.relative(analytic, fd),
            simall_changes=int(np.count_nonzero(plus[:, 2] != minus[:, 2])),
        ))
        snapshot(args.out, log)
    if args.measure_width:
        from .response_width import compare as compare_width

        def encoded(group):
            buffers = jax.device_put(prepare(group), device)
            return jax.block_until_ready(prep(buffers)[0])

        log["response_width"] = compare_width(
            x, encoded, evolve, opts, solver.model.PE.k_axis_perturbations, device
        )
    log["end"] = time.time()
    snapshot(args.out, log)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("positions", "data", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument(
        "--sources", action="store_true",
        help="Use four-column optics in both arms and compare five-field emission",
    )
    parser.add_argument(
        "--measure-width", action="store_true",
        help="Compare two eight-row perturbation launches with a sixteen-row launch",
    )
    run(parser.parse_args())
