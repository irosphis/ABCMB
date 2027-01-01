"""Six physical response columns and one Planck pullback on the compact ABCMB grid.

This is a live-gradient measurement. The 32-chain production driver can
continue to use its frozen proposal without compiling these operators.
"""

import argparse
from dataclasses import asdict, replace
from pathlib import Path
import json
import time

import jax
import jax.numpy as jnp
import numpy as np

from . import pipeline, mode_budget
from .common_endpoints import reference, FIDUCIAL
from .measure import begin, digest, measured, save, snapshot
from .stream import paired_background
from .run_pipeline import selected_batches

MATCHED = "7f3569ece4dd8a224375aa2e4663b5024643b606189f2cbf331ba1fef07661d2"
N = 8
SIZE = 6
STEPS = (0.4, 0.12, 0.04)


def pairs(row, scales, radius):
    """Four dynamical pairs first, then two primordial pairs with control copies."""
    if row.shape != (27,) or scales.shape != row.shape or np.any(scales <= 0) or radius <= 0:
        raise ValueError("Require all 27 sampled coordinates and positive scales")
    x = np.broadcast_to(row, (2 * N, len(row))).copy()
    for j in range(6):
        x[2 * j : 2 * j + 2, j] += scales[j] * radius * np.array([1.0, -1.0])
    return x.reshape(2, N, -1)


def difference(plus, minus, radius):
    # Exact bin lookup contributes to the value, never to the smooth derivative.
    if plus.shape != minus.shape or plus.shape[-1] != 4 or radius <= 0:
        raise ValueError("Need matching Plik, Commander, SimAll and prior records")
    return (plus - minus)[..., [0, 1, 3]].sum(axis=-1) / (2 * radius)


def validate(c, parts, grad, flags):
    if (
        c.shape != (N, 4, 2509)
        or parts.shape != (N, 4)
        or grad.shape != (N, 27)
        or flags.shape != (N, 164, 4)
        or any(not np.isfinite(a).all() for a in (c, parts, grad))
        or np.any(c[..., :2])
        or np.any(flags[..., 0])
        or np.any(flags[..., 3] != 500)
        or np.any(flags[..., 1] <= flags[..., 2])
        or np.any(flags[..., 2] < 0)
    ):
        raise ArithmeticError("Invalid physical response")


def relative(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(a), 1.0e-30))


def prepare_background(native, encode, sample):
    """Build the two-worker producer and one device-side table encoder."""
    (cpu, unpack), info = paired_background(native, sample, dual=True, split=True, workers=2)
    return cpu, pipeline.prepare_pairs(unpack, encode), info


def angular_tables(ss, chi, measure, clock):
    from projection import compact_projector, compact_lens, lens_map
    from projection.multipoles import basis, matrix, replace as with_matrix

    _, cache, aux, info = compact_projector.band_layout(ss, chi, measure, clock, native=False)
    q = matrix(*basis(ss), degree=5, dl=False)
    angular = with_matrix((compact_lens.build(), lens_map.build(ss, compact=True)), q)
    info.update(compact_lensing=compact_projector.metadata(), quintic_sha256=digest(q))
    return jax.block_until_ready((cache, angular, aux)), info


def options(kernel, *, passive_tau=False):
    from . import prebuild

    opts, directions = prebuild.configuration("together", kernel)
    if directions != 4:
        raise ValueError("Use the four physical derivatives of the compact system")
    opts = replace(opts, merge_saves=True, passive_tau=passive_tau)
    return opts


def build_physics(rows, opts, out, log, *, controller="weighted_response", chemistry=None):
    """The same direct solve and all six physical derivatives in both entry points."""
    from boltzmann import stages
    from endpoint import Endpoint
    from projection import compact_response
    from projection.options import Projection
    from research.planck.hmc.operator.device.coefficients import Grid
    from research.planck.hmc.operator.device.stages import interfaces
    from .evolution import solve
    from .saha import activate

    if rows.shape != (N, 6):
        raise ValueError("Use exactly eight physical rows for the live response")
    solver, log["model_s"] = measured(
        lambda y: Endpoint(
            y,
            projection=Projection("float32", 0.125, "float32", "full"),
            atomic_rates=True,
            external_ode=True,
            node_design=mode_budget.DESIGN,
        ),
        jnp.asarray(rows[:2]),
    )
    physical = "guarded164" if controller == "shared_response" else "weighted164"
    log["evolution_profile"] = mode_budget.physical_record(physical, solver.model)
    pe, ss = solver.model.PE, solver.model.SS
    grid = np.asarray(pe.k_axis_perturbations)
    encode, decode = interfaces(pe, Grid())
    start = time.perf_counter()
    history = activate(solver.model)
    if chemistry:
        from .thermal_dense import parallel_output

        if chemistry == "binary":
            from .thermal_clock import ClockedChemistry as hydrogen
        elif chemistry == "hydrogen":
            from .thermal_rodas import HydrogenRodas as hydrogen
        else:
            raise ValueError("Unknown hydrogen step rule for a live response")
        history = parallel_output(history, chemistry=hydrogen)
    _, (native, _, _) = stages(
        history,
        map_recombination=True,
        late_tau=True,
        integral_order=4,
        external_ode=True,
    )
    cpu, prep, log["background"] = prepare_background(native, encode, rows)
    chi, measure, clock = reference(solver, cpu, prep, N, with_clock=True)
    log["host_setup_s"] = time.perf_counter() - start
    save(out, "reference", chi=chi, measure=measure, k=grid)
    start = time.perf_counter()
    geometry, info = angular_tables(ss, chi, measure, clock)
    log.update(common=info, grid_s=time.perf_counter() - start)
    evolve = jax.jit(solve(grid, N, opts, controller=controller))
    jacobian = pipeline.projection(decode, compact_response.operator(ss, info), N)
    return solver, cpu, prep, evolve, jacobian, geometry, decode


def run(args):
    import modax
    from projection import compact_response
    from score import make_force, pullback
    from target import build_target
    from . import step_limit

    modax.set_precision("single")
    out = args.out
    log = begin(out, "band-force", ["modax-solvers", "numba-enzyme-cuda", "clipy-like"])
    kernel = step_limit.describe()
    compare_steps = getattr(args, "shared_steps", False)
    if compare_steps != bool(kernel.get("shared_steps")):
        raise ValueError("The shared-step comparison needs its own overlay")
    controller = "shared_response" if compare_steps else "weighted_response"
    opts = options(kernel, passive_tau=compare_steps)
    spec = json.loads((Path(__file__).parents[2] / "nuisance.json").read_text())
    names, _, scales, score, _ = build_target(args.data, spec)
    force = make_force(score)
    ids, x, recorded = selected_batches(args.positions, names, SIZE)
    if x.shape != (SIZE, N, 27) or digest(x) != MATCHED:
        raise ValueError("Use the 48 matched inputs of the integrated comparison")
    log.update(
        names=names,
        batch=N,
        scales=scales.tolist(),
        input_sha256=digest(x),
        kernel=kernel,
        options=asdict(opts),
        rounds=ids.tolist(),
        atomic_rates=True,
        components=["Plik", "Commander", "SimAll", "prior"],
        lens_reconstruction=False,
        smooth_terms=[0, 1, 3],
        reference=FIDUCIAL,
        controller=controller,
    )
    snapshot(out, log)
    solver, cpu, prep, evolve, jacobian, geometry, decode = build_physics(
        x[0, :, :6], opts, out, log, controller=controller
    )
    if compare_steps:
        from . import shared_force

        methods = shared_force.controls(solver, opts, evolve, lanes="lane_saves" in kernel)
    ss, device = solver.model.SS, solver.gpu
    info = log["common"]
    chi = geometry[0].chi
    snapshot(out, log)
    transpose = pipeline.projection(decode, compact_response.operator(ss, info, force), N)

    @jax.jit
    def columns(rows, h, t, bg, data):
        c, jac = jacobian(h, t, bg, data)
        parts, gx, gc = force(rows, c)
        return c, parts, pullback(gx, gc, jac), jac

    def prepare(rows):
        return cpu(rows[:, :6])

    def evolution(host):
        physical, bg = jax.block_until_ready(prep(jax.device_put(host, device)))
        (h, flags, work), dt = measured(evolve, *physical)
        return (h, physical[-1], bg), flags, work, dt

    def check_geometry(times, bg):
        separate, _ = pipeline.geometry(ss, bg[0], times)
        ratio = np.asarray(separate[:, 0] / chi[0])
        if np.max(abs(ratio - 1)) > info["schedule"]["margin"] or not np.isfinite(ratio).all():
            raise ArithmeticError("Physical input outside the supported band geometry")
        return ratio.tolist()

    calls = log["calls"]

    def consume(rows, host):
        index = len(calls)
        y = jax.device_put(rows, device)
        before = time.perf_counter()
        if compare_steps:
            physical, bg = jax.block_until_ready(prep(jax.device_put(host, device)))
            prep_s = time.perf_counter() - before
            (h, flags, work), control, response_cost = shared_force.evaluate(
                methods, physical, index
            )
            state = (h, physical[-1], bg)
            ode_s = response_cost["seconds"]["shared"]

            def control_columns():
                return shared_force.write_control(
                    out, index, columns, y, control, physical[-1], bg, geometry, recorded[index]
                )

            if index % 2:
                response_cost["original_columns_s"], response_cost["original_window"] = (
                    control_columns()
                )
        else:
            state, flags, work, ode_s = evolution(host)
            prep_s = time.perf_counter() - before - ode_s
        history, times, bg = state
        if history.shape != (5, N, 164, 500, 25):
            raise ValueError("Unexpected physical history")
        ratio = check_geometry(times, bg)
        if index == 0:
            print("First physical solve", ode_s, flush=True)
        order = ("columns", "transpose") if index % 2 == 0 else ("transpose", "columns")
        result = {}
        cost = dict(preparation_s=prep_s, evolution_s=ode_s, order=order)
        for key in order:
            f, arguments = (
                (columns, (y, *state, geometry))
                if key == "columns"
                else (transpose, (*state, geometry, y))
            )
            start = time.time()
            result[key], cost[key + "_s"] = measured(f, *arguments)
            if compare_steps and key == "columns":
                response_cost["shared_window"] = (start, time.time())
            if index == 0:
                memory = f.lower(*arguments).compile().memory_analysis()
                log.setdefault("optical_bytes", {})[key] = {
                    k: getattr(memory, k + "_size_in_bytes")
                    for k in ("argument", "output", "alias", "temp")
                }
                print("First optical call", key, cost[key + "_s"], flush=True)
        if compare_steps:
            if index % 2 == 0:
                response_cost["original_columns_s"], response_cost["original_window"] = (
                    control_columns()
                )
            cost["response_comparison"] = response_cost
        c, parts, grad, jac = result["columns"]
        ct, pt, gt = result["transpose"]
        if any(v.devices() != {device} for v in (c, parts, grad, jac, ct, pt, gt, flags)):
            raise ValueError("The measured projection left the GPU")
        arrays = jax.device_get(
            dict(
                rows=y,
                c=c,
                parts=parts,
                grad=grad,
                transpose_c=ct,
                transpose_parts=pt,
                transpose_grad=gt,
                recorded=recorded[index],
                stats=flags,
                work=work,
            )
        )
        for prefix in ("", "transpose_"):
            validate(*(arrays[prefix + k] for k in ("c", "parts", "grad")), arrays["stats"])
        save(out, f"dual_{index:03d}", **arrays)
        if index == 0:
            save(out, "columns", jac=jac)
        rel = relative(
            arrays["grad"][:, :6] * scales[:6], arrays["transpose_grad"][:, :6] * scales[:6]
        )
        calls[str(index)] = dict(
            **cost, relative=rel, ratio=ratio, peak_bytes=device.memory_stats()["peak_bytes_in_use"]
        )
        snapshot(out, log)
        print(
            "Response",
            index,
            round(ode_s, 4),
            round(cost["columns_s"], 4),
            round(cost["transpose_s"], 4),
            rel,
            flush=True,
        )
        return arrays, cost

    data, log["queue"] = pipeline.stream(x, prepare, consume, overlap=True)
    log["physical_end"] = time.time()
    snapshot(out, log)
    # Perturb the original positions in parameter space. Never use the
    # precomputed Jacobian to emulate the finite-difference forward call.
    start = time.perf_counter()
    sample = x[0, 0]
    smooth = data[0]["grad"][0] * scales
    nvals = np.arange(6, len(sample))
    log["finite_differences"] = []
    for i, radius in enumerate(STEPS):
        checked = []
        for rows in pairs(sample, scales, radius):
            state, flags, _, _ = evolution(prepare(rows))
            check_geometry(state[1], state[2])
            c, terms, g, _ = jax.device_get(columns(jax.device_put(rows, device), *state, geometry))
            validate(c, terms, g, np.asarray(flags))
            checked.append(terms)
        varied = np.concatenate(checked)
        fd = difference(varied[:12:2], varied[1:12:2], radius)
        # One common sky for the foreground finite differences. Use the
        # largest centered step that is inside every declared prior.
        step = radius
        for _ in range(15):
            shifts = np.eye(len(sample))[nvals] * scales * step
            nuisance = np.concatenate([sample + shifts, sample - shifts])
            spectrum = jnp.broadcast_to(jnp.asarray(data[0]["c"][0]), (len(nuisance), 4, 2509))
            result = np.asarray(score(jnp.asarray(nuisance), spectrum))
            if np.isfinite(result).all():
                break
            step *= 0.5
        else:
            raise ValueError("No interior nuisance difference stencil")
        nuisance_fd = difference(*np.split(result, 2), step)
        save(out, f"differences_{i}", row=sample, cosmology=varied, nuisance=result, ad=smooth)
        log["finite_differences"].append(
            dict(
                step=radius,
                nuisance_step=step,
                analytic_scaled=smooth.tolist(),
                fd_scaled=np.r_[fd, nuisance_fd].tolist(),
                cosmology_relative=relative(smooth[:6], fd),
                nuisance_relative=relative(smooth[6:], nuisance_fd),
                changed_simall_pairs=int(np.count_nonzero(varied[:12:2, 2] != varied[1:12:2, 2])),
                repeat_max_abs=float(np.max(abs(varied[12:] - data[0]["parts"][0]))),
            )
        )
        snapshot(out, log)
        print(
            "Smooth finite differences",
            radius,
            relative(smooth[:6], fd),
            relative(smooth[6:], nuisance_fd),
            flush=True,
        )
    log.update(differences_s=time.perf_counter() - start, end=time.time())
    snapshot(out, log)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("positions", "data", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--shared-steps", action="store_true")
    run(p.parse_args())
