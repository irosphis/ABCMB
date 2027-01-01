"""Compare three FP64 HyRex integrators through identical 164-mode Planck operators.

Each method builds its own fiducial radial cache as it would in the sampler.
A synchronized serial comparison separates host cost from GPU overlap.
"""

from itertools import permutations
import time

import jax
import numpy as np
from research.planck.hmc.operator.device.coefficients import Grid
from research.planck.hmc.operator.device.stages import interfaces

from . import growth_replay, mode_budget, pipeline
from .common_endpoints import FIDUCIAL, reference
from .compact_replay import controller_layouts
from .endpoint_batch import checked_result, prepare_batch
from .evolution import solve
from .measure import digest, measured, save, snapshot
from .phase_precision import PhasePrecision
from .regime_endpoints import counters
from .thermal_values import endpoint_settings
from .thermal_workers import parallel_background

METHODS = ("kvaerno3", "rodas5p", "hydrogen")
CLOCK_METHODS = ("kvaerno3", "binary", "hydrogen")
SCOPES = {"kvaerno3": False, "rodas5p": "all", "hydrogen": "hydrogen", "binary": "binary"}
ORDERS = tuple(permutations(range(len(METHODS))))


def order(group):
    """Rotate all device orderings and mirror the host order within a group."""
    seq = ORDERS[group % len(ORDERS)]
    return seq + seq[::-1]


def run(args):
    methods = CLOCK_METHODS if getattr(args, "binary_clock", False) else METHODS
    log, x, recorded, solver, k, opts, decode, cpu, prep, score = prepare_batch(
        args,
        refinement=False,
        phase_comparison=True,
        population=True,
        wide_thermal=True,
        node_design=mode_budget.DESIGN,
    )
    n, device = len(x[0]), solver.gpu
    if log["refinement"].get("ceiling_scope") != "growth" or len(k) != 164 or n != 16:
        raise ValueError("Use the growth overlay and 16 by 164 physical modes")
    method = "combined164"
    reader = PhasePrecision(None, "sss")
    engine = growth_replay.engine(
        solver.model, solve(k, n, opts, value_ffi=reader, controller="guarded")
    )
    log.update(name="thermal-sky", fiducial=FIDUCIAL, precision=reader.record(), methods={})
    hosts, stages = [], []
    for i, key in enumerate(methods):
        thermal = endpoint_settings(
            opacity=True, thermal_lu=True, batch_width=8, thermal_rodas=SCOPES[key]
        )
        if i == 0:
            if log.pop("endpoint_thermal") != thermal:
                raise ValueError("Expected the parallel Kvaerno3 reference")
            host_s = log["prepare_s"]
        else:
            started = time.perf_counter()
            (cpu, unpack), layout = parallel_background(
                solver.model, x[0, :, :6], thermal_rodas=SCOPES[key]
            )
            if layout != log["host"]:
                raise ValueError("The physical transfer layout changed")
            encode, _ = interfaces(solver.model.PE, Grid())
            prep = pipeline.prepare_pairs(unpack, encode)
            host_s = time.perf_counter() - started
        (chi, measure, clock), fiducial_s = measured(
            lambda: reference(solver, cpu, prep, n, with_clock=True)
        )
        started = time.perf_counter()
        maps, info, chi0 = controller_layouts(
            solver, decode, score, chi, measure, n, clock, growth=True
        )
        evaluate, geometry = maps[method]
        common = dict(
            endpoint_thermal=thermal,
            prepare_s=host_s,
            fiducial_s=fiducial_s,
            grid_s=time.perf_counter() - started,
            common=info,
            reference_sha256=digest((chi, measure)),
        )
        growth_replay.check(dict(log, common=info))
        log["methods"][key] = common
        save(args.out, "reference_" + key, chi=chi, measure=measure, rows=np.asarray(FIDUCIAL))
        hosts.append(cpu)
        stages.append((prep, evaluate, geometry, chi0, info["schedule"]["margin"]))
        snapshot(args.out, log)
        print("Prepared", key, host_s, fiducial_s, common["grid_s"], flush=True)

    @jax.jit
    def scale(bg, times, chi0):
        grid, _ = pipeline.geometry(solver.model.SS, bg[0], times)
        return grid[:, 0] / chi0

    def transfer(prep, buffer):
        return prep(jax.device_put(buffer, device))

    def compute(group, block, prefix):
        buffers = [None] * len(methods)
        timings = [[] for _ in methods]
        # Time the host twice per input with balanced first and last positions.
        plan = order(group)
        for j in plan:
            buffers[j], elapsed = measured(hosts[j], block[:, :6])
            timings[j].append(elapsed)
        record = dict(host_order=plan)
        rows = jax.device_put(block, device)
        for j in plan[: len(methods)]:
            key = methods[j]
            prep, evaluate, geometry, chi0, margin = stages[j]
            (physical, bg), transfer_s = measured(transfer, prep, buffers[j])
            ratio = np.asarray(scale(bg, physical[-1], chi0))
            if not np.isfinite(ratio).all() or np.max(abs(ratio - 1)) > margin:
                raise ValueError("The replay would require the moving-grid fallback")
            (h, status, work), ode = measured(engine, *physical, bg[0])
            if (
                h.shape != (1, n, 164, 500, 5)
                or h.dtype != np.float64
                or status.devices() != {device}
            ):
                raise ValueError("The five-field observer or its placement changed")
            (c, parts), dt = measured(evaluate, rows, h, physical[-1], bg, geometry)
            if c.devices() != {device} or parts.devices() != {device}:
                raise ValueError("The sky or likelihood left the GPU")
            result = dict(c=np.asarray(c), parts=np.asarray(parts), stats=np.asarray(status))
            delta = checked_result(result, recorded[group], modes=len(k))
            record[key] = dict(
                host_s=timings[j],
                transfer_s=transfer_s,
                ode_s=ode,
                project_score_s=dt,
                component_max=delta,
                scale=ratio.tolist(),
                status_sha256=digest(result["stats"]),
                **counters(result["stats"], np.asarray(work)),
            )
            save(
                args.out, f"{prefix}{key}_{group:03d}",
                rows=block, recorded=recorded[group], **result,
            )
            del h, status, work, c, parts
        record["peak_bytes"] = device.memory_stats()["peak_bytes_in_use"]
        return record, np.mean(timings, axis=1)

    for group, block in enumerate(x):
        record, times = compute(group, block, "")
        log["calls"][str(group)] = record
        log["completed"] = group + 1
        snapshot(args.out, log)
        print("Thermal group", group + 1, len(x), times, flush=True)
    log["end"] = time.time()
    snapshot(args.out, log)
    if methods == CLOCK_METHODS:
        from .clock_pairs import neighbours

        # Preserve the 72-group timing population. Stress measurements start
        # only after that timer stops, in the same compiled programs.
        log["neighbours"] = {}
        for group, block in enumerate(x):
            trial, _, _ = neighbours(group, block)
            record, _ = compute(group, trial, "adjacent_")
            log["neighbours"][str(group)] = record
            if group % 12 == 0:
                repeated, _ = compute(group, block, "repeat_")
                log.setdefault("repeats", {})[str(group)] = repeated
            snapshot(args.out, log)
            print("Adjacent group", group + 1, len(x), flush=True)
        log["neighbour_end"] = time.time()
        snapshot(args.out, log)
