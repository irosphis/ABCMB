"""Time FP64 integration through the five physical channels, excluding projection and scoring."""

import argparse
from dataclasses import asdict
import hashlib
from importlib.metadata import version
import os
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np
from research.planck.hmc.operator.device.coefficients import Grid
from research.planck.hmc.operator.device.stages import interfaces

from . import evolution, source_tiles, source_moments
from .endpoint_batch import read
from .pipeline import prepare_pairs
from .reader import launch_plan
from .step_limit import describe
from .stream import paired_background
from .thermal_device_replay import model_at, timed, write
from .thermal_values import producer


def prepare_images(config):
    """Use the current GPU target. Record which images were already staged."""
    import modax
    from modax._jax_numba_custom_call import target_kernel, compile_target
    from modax._solve import make_generated_kernel, solver_argtypes

    if modax.target != "cuda" or modax.precision != "double":
        raise RuntimeError("Expected CUDA and FP64")
    record = dict(target=list(compile_target()), images=[])
    for phase in (0, 2, 3):
        for direct in (True, False):
            started = time.perf_counter()
            system, opts, _, _, params = launch_plan(config, 0, phase, physical_sources=direct)
            kernel, block = make_generated_kernel(system, params, opts)
            f = target_kernel(kernel)
            data = f.compile(tuple(solver_argtypes(True, False))).cres.metadata
            info = dict(
                phase=phase,
                physical_sources=direct,
                parameters=params,
                outputs=system.n_hook,
                threads=int(block),
                elapsed_s=time.perf_counter() - started,
                cache_hits=int(sum(f.stats.cache_hits.values())),
                cache_misses=int(sum(f.stats.cache_misses.values())),
                cubin_sha256=hashlib.sha256(data["cubin"]).hexdigest(),
            )
            record["images"].append(info)
            print("Image", info, flush=True)
    return record


@jax.jit
def audit(left, right):
    """Reduce on device. Transfer only per-mode diagnostics and per-channel errors."""
    a, sa, wa = left
    b, sb, wb = right
    if a.shape != b.shape or a.shape[0] != 1 or a.shape[-1] != 5 or sa.shape[:2] != a.shape[1:3]:
        raise ValueError("Incompatible channel or status arrays")
    valid = (
        jnp.all((sa[..., 0] == 0) & (sa[..., 3] == a.shape[-2]))
        & jnp.all(sa == sb)
        & jnp.all(wa == wb)
    )
    valid &= jnp.all(jnp.isfinite(b)) & jnp.all(jnp.isfinite(a))
    valid &= jnp.all(b[..., -1, :4] == 0.0)
    delta = jnp.abs(a - b)
    axes = (0, 1, 2, 3)
    scaled = jnp.max(delta / (1 + jnp.abs(a)), axis=axes)
    relative = jnp.sqrt(jnp.sum(delta * delta, axis=axes) / jnp.sum(a * a, axis=axes))
    return valid, scaled, relative, jnp.sum(wa, axis=(0, 1))


@jax.jit
def work_delta(left, right):
    """Distinguish a solver failure from a changed adaptive path."""
    fields, a, u = left
    alternative, b, v = right
    complete = jnp.all(
        (a[..., 0] == 0)
        & (b[..., 0] == 0)
        & (a[..., 3] == fields.shape[3])
        & (b[..., 3] == fields.shape[3])
    )
    finite = jnp.all(jnp.isfinite(fields)) & jnp.all(jnp.isfinite(alternative))
    changed = jnp.any(u != v, axis=-1)
    same = ~jnp.any(changed, axis=-1)
    delta = alternative - fields

    def norm(group):
        include = group[None, :, :, None, None]
        numer = jnp.sum(jnp.where(include, delta**2, 0), axis=(0, 1, 2, 3))
        denom = jnp.sum(fields**2, axis=(0, 1, 2, 3))
        return jnp.sqrt(numer / denom)

    return dict(
        complete=complete,
        finite=finite,
        observer_zero=jnp.all(alternative[..., -1, :4] == 0),
        modes=same.size,
        changed_modes=jnp.sum(~same),
        changed_per_phase=jnp.sum(changed, axis=(0, 1)),
        first_changed_per_phase=jnp.sum(changed & (jnp.cumsum(changed, axis=-1) == 1), axis=(0, 1)),
        direct_steps=jnp.sum(v, axis=(0, 1)),
        unchanged_work_l2=norm(same),
        changed_work_l2=norm(~same),
    )


def same_history(model, config, inputs):
    """Run both observation formulas on exactly the same saved 25-state trajectory."""
    pe, ss = model.PE, model.SS
    k = pe.k_axis_perturbations
    table, start, cut, initial, times, z, dz = inputs
    standard = jax.jit(evolution.solve(k, len(times[0]), config))
    raw, status, work = standard(table, start, cut, initial, times)
    emit = jax.jit(source_tiles.emitter(pe, ss))
    left = emit(raw, times, k, z, dz)

    @jax.jit
    def moment(h, s, cuts, bg):
        coeff = source_moments.constants(pe, ss, s, bg)
        return source_moments.dense(h, coeff, k, cuts)

    right = moment(raw, times, cut, z)
    valid, scaled, relative, steps = jax.device_get(
        audit((left, status, work), (right, status, work))
    )
    return dict(
        valid=bool(valid),
        scaled=scaled.tolist(),
        relative_l2=relative.tolist(),
        steps=steps.tolist(),
    )


def stats(f, inputs):
    info = f.lower(*inputs).compile().memory_analysis()
    return dict(
        temporary=info.temp_size_in_bytes,
        output=info.output_size_in_bytes,
        inputs=info.argument_size_in_bytes,
        alias=info.alias_size_in_bytes,
    )


def run(path, out, groups, time_panels=None, matched_nodes=None, diagnose=False):
    rows, _, _, src = read(path, population=True)
    ids = np.r_[0, np.linspace(1, len(rows) - 1, groups, dtype=int)]
    if not 2 <= groups < len(rows) or groups % 2 or not jax.config.x64_enabled:
        raise ValueError("Use an even number of paired groups and enable FP64")
    selected = np.ascontiguousarray(rows[ids, :, :6])
    width = selected.shape[1]
    device = jax.devices()[0]
    config = evolution.Options(compact=True, early_system=True, drop_frozen=True, scan_phases=True)
    source = describe()
    if not source.get("physical_sources"):
        raise RuntimeError("Load the isolated source overlay")
    record = dict(
        device=device.device_kind,
        backend=device.platform,
        versions={
            k: version(k) for k in ("jax", "jaxlib", "modax-solvers", "numba", "numba-cuda-mlir")
        },
        groups=ids.tolist(),
        width=width,
        stream_sha256=src,
        kernel=source,
        options=asdict(config),
        thermal="host opacity pairs with pivoted LU",
        cache=os.environ.get("ABCMB_MODAX_CACHE") == "1",
        warm=[],
        diagnostic=diagnose,
        qualified=True,
        channel_order=["temperature", "velocity", "dipole", "polarization", "matter"],
    )
    if device.platform == "gpu":
        record["compilation"] = prepare_images(config)
    write(out, record)
    with jax.default_device(jax.devices("cpu")[0]):
        model, record["model_s"] = timed(model_at, jnp.asarray(selected[0]))
        native = producer(model, "opacity", thermal_lu=True)
        (callback, unpack), record["layout"] = paired_background(
            native, selected[0], dual=False, workers=2, split=True
        )
    resident = jax.tree.map(
        lambda a: jax.device_put(a, device) if isinstance(a, (np.ndarray, jax.Array)) else a, model
    )
    encode, _ = interfaces(resident.PE, Grid())
    prepare = prepare_pairs(unpack, encode)
    arms = {}
    for name, builder in (("compact", source_tiles.build), ("direct", source_moments.build)):
        integrate, _ = builder(resident.PE, resident.SS, width, config)
        arms[name] = jax.jit(integrate)
    for j, x in enumerate(selected):
        data, host = timed(callback, x)
        (physical, bg), pre = timed(prepare, jax.device_put(data, device))
        inputs = (*physical, bg[0], None)
        result = {}
        info = dict(host_s=host, encode_s=pre)
        for label in ("compact", "direct") if j % 2 == 0 else ("direct", "compact"):
            result[label], info[label + "_s"] = timed(arms[label], *inputs)
            if any(a.devices() != {device} for a in result[label]):
                raise RuntimeError("A physical output escaped the selected device")
        check = jax.device_get(audit(result["compact"], result["direct"]))
        valid, scaled, relative, steps = check
        info.update(
            same_work_and_valid=bool(valid),
            steps=steps.tolist(),
            scaled=scaled.tolist(),
            relative_l2=relative.tolist(),
        )
        details = jax.device_get(work_delta(result["compact"], result["direct"]))
        info["work_delta"] = {k: np.asarray(a).tolist() for k, a in details.items()}
        qualified = bool(valid and np.isfinite(relative).all() and max(relative) <= 1.0e-9)
        record["qualified"] &= qualified
        if (
            not all(details[k] for k in ("complete", "finite", "observer_zero"))
            or not np.isfinite(relative).all()
            or (not qualified and not diagnose)
        ):
            record["stopped_at"] = j
            if np.isfinite(relative).all():
                record["failure"] = info
                write(out, record)
            raise ArithmeticError(info)
        del result
        if j == 0:
            record["cold"] = info
            record["memory"] = {key: stats(f, inputs) for key, f in arms.items()}
        else:
            record["warm"].append(info)
        record["peak_bytes"] = (device.memory_stats() or {}).get("peak_bytes_in_use")
        write(out, record)
        print(
            "Physical", int(ids[j]), info["compact_s"], info["direct_s"], max(relative), flush=True
        )
    times = np.array([[t["compact_s"], t["direct_s"]] for t in record["warm"]])
    record.update(
        median_s=dict(zip(arms, np.median(times, axis=0).tolist(), strict=True)),
        paired_median=float(np.median(times[:, 0] / times[:, 1])),
        faster=int(np.sum(times[:, 0] > times[:, 1])),
    )
    write(out, record)
    if diagnose:
        # This is a separate, untimed audit. Never feed diagnostic outputs to the score.
        record["same_history"] = same_history(resident, config, inputs)
        record["same_history"]["group"] = int(ids[-1])
        write(out, record)
        print("Same history", record["same_history"]["relative_l2"], flush=True)
    # Measure after the main experiment to keep its timers and peak allocations independent.
    if time_panels is not None:
        from .time_device import replay

        def inputs_for(rows):
            return prepare(jax.device_put(callback(rows), device))

        matched = None
        if matched_nodes is not None:
            from .time_inputs import selected_groups

            pairs, _, _, original = selected_groups(path, 16)
            if original != src:
                raise ValueError("Position stream changed during replay")
            matched = (pairs.reshape(32, 27), resident.PE.k_axis_perturbations, matched_nodes)
        path_name = "compact" if diagnose else "direct"
        replay(
            resident.SS,
            inputs_for,
            arms[path_name],
            selected,
            ids,
            src,
            time_panels,
            matched=matched,
            source_path=path_name,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--groups", type=int, default=12)
    p.add_argument(
        "--time-panels",
        type=Path,
        help="Write a second, high-wave-only comparison after the source replay",
    )
    p.add_argument(
        "--matched-nodes",
        type=Path,
        help="Also export complete primary nodes and linear potentials for the 32 held-out inputs",
    )
    p.add_argument(
        "--diagnose-work",
        action="store_true",
        help="Keep finite unqualified timings for diagnosis. Only use the compact reader in the separate optical test",
    )
    args = p.parse_args()
    if args.matched_nodes and (
        not args.time_panels
        or args.matched_nodes.suffix != ".npz"
        or args.matched_nodes.resolve()
        in {x.resolve() for x in (args.inputs, args.out, args.time_panels)}
    ):
        p.error("Supply --time-panels and a distinct .npz destination for matched nodes")
    if args.time_panels and args.time_panels.resolve() == args.out.resolve():
        p.error("Use different output files for the two experiments")
    run(
        args.inputs, args.out, args.groups, args.time_panels, args.matched_nodes, args.diagnose_work
    )
