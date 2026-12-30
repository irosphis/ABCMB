"""Compare three physical designs for the four sensitivities after the projection run."""

from dataclasses import asdict, replace
from functools import partial
import time

import jax
import jax.numpy as jnp
import numpy as np

from .measure import save, snapshot


def options(config):
    """Omit output grouping to isolate the change in each thread's ODE system."""
    base = replace(
        config,
        save_windows=(),
        early_system=False,
        sensitivity_budget=0,
        max_directions_per_thread=1,
    )
    early = replace(base, early_system=True)
    return dict(
        union=base,
        early=early,
        budget=replace(early, max_directions_per_thread=None, sensitivity_budget=330),
    )


def dynamics_options(config):
    """Hold the early equations fixed and isolate zero directions or a new time variable."""
    base = options(config)["early"]
    return dict(
        early=base,
        quiet=replace(base, quiet_prefix=(120, 120, 55, 0)),
        radiation=replace(base, time_axis="radiation"),
    )


def ordering_options(config, *, storage=False):
    """Cross the LU ordering with a separate step policy on tangent copies."""
    if (
        not config.early_system
        or config.stage_loop
        or config.window_control
        or config.directed_control
        or config.storage_control
        or config.colour_control
    ):
        raise ValueError("Expected the native unrolled early system")
    paths = dict(
        native=config,
        directed=replace(config, directed_control=True),
        window=replace(config, window_control=True),
        combined=replace(config, directed_control=True, window_control=True),
    )
    if storage:
        paths["slots"] = replace(config, storage_control=True)
        paths["together"] = replace(paths["combined"], storage_control=True)
    return paths


def order(i, labels):
    """Rotate the first launch, then reverse the second half of a six-batch comparison."""
    if len(labels) in (10, 12):
        # Three distinct rotations and their reversals balance pair order.
        shift = 3 * (i // 2) % len(labels)
        row = labels[shift:] + labels[:shift]
        return row if i % 2 == 0 else row[::-1]
    if len(labels) == 7:
        # Reverse each adjacent pair. Every arm precedes any other exactly three times.
        shift = (2 * (i // 2)) % 7
        row = labels[shift:] + labels[:shift]
        return row if i % 2 == 0 else row[::-1]
    if len(labels) == 6:
        # With six batches each arm occupies each rank exactly once.
        return tuple(labels[(j + i) % 6] for j in (0, 1, 5, 2, 4, 3))
    if len(labels) == 5:
        start = (i // 2) % 3
        row = labels[start:] + labels[:start]
        return row if i % 2 == 0 else row[::-1]
    if len(labels) == 4:
        # Each pair of arms appears in each order on three matched batches.
        starts = ((0, 1, 2, 3), (1, 3, 0, 2), (2, 1, 3, 0))
        order4 = tuple(labels[j] for j in starts[(i // 2) % 3])
        return order4 if i % 2 == 0 else order4[::-1]
    if len(labels) == 2:
        return labels if i % 2 == 0 else labels[::-1]
    if len(labels) != 3:
        raise ValueError("Expected the three fixed hierarchy layouts")
    q = i % 3
    seq = labels[q:] + labels[:q]
    return seq if (i // 3) % 2 == 0 else seq[::-1]


def profile(
    out,
    log,
    x,
    recorded,
    k,
    config,
    prepare,
    consume,
    check,
    reference,
    secant,
    *,
    dynamics=False,
    affine=False,
    ordering=False,
):
    """Run on identical host arrays. Time only the synchronized evolution for each layout."""
    import resource
    from .evolution import solve
    from .reader import gpu_resources

    choices = dynamics_options(config) if dynamics else options(config)
    tag = "dynamics" if dynamics else "regime"
    section = "dynamics" if dynamics else "regimes"
    if ordering:
        kernel = log["kernel"]
        if (
            dynamics
            or affine
            or kernel.get("ordering") != "probe"
            or kernel.get("ceiling_scope") != "probe"
            or kernel.get("saves") != "selection"
        ):
            raise ValueError("Expected separate ordering and anchored reader controls")
        choices = ordering_options(config, storage=kernel.get("stage_storage") == "probe")
        tag = section = "ordering"
    if affine:
        if dynamics or config.time_axis != "log" or config.normalize_growth or not config.compact:
            raise ValueError("Affine controls require the compact log-time system")
        choices = dict(coloured=replace(config, colour_control=True), direct=config)
        if log.get("kernel", {}).get("stages") == "rolled":
            if config.stage_loop:
                raise ValueError("Expected the unrolled primary control")
            choices["rolled"] = replace(config, stage_loop=True, fused=False)
            if log["kernel"].get("coupling") == "early_channels":
                if not config.early_system or config.max_directions_per_thread != 1:
                    raise ValueError("Use the one-direction early system to profile the coupling")
                choices["coupled"] = choices["rolled"]
                choices["rolled"] = replace(choices["coupled"], nested_control=True)
                if log["kernel"].get("stage_fields") == "repeated_time":
                    choices["fields"] = choices["coupled"]
                    choices["coupled"] = replace(choices["fields"], repeat_control=True)
                if log["kernel"].get("saves") == "selection":
                    choices["full_saves"] = replace(choices["coupled"], full_saves_control=True)
        if log["kernel"].get("ceiling_scope") == "probe":
            choices["window"] = replace(choices["fields"], window_control=True)
        tag = section = "jacobians"
    if len(x) < 6 or len(x[0]) != 8 or config.wave_tiles != 1:
        raise ValueError("Profile full eight-row batches")
    call = {}
    for key, v in choices.items():
        fn = solve(k, 8, v)
        if v.quiet_prefix:
            fn = partial(fn, audit_skips=True)
        call[key] = jax.jit(fn)
    trace = log[section] = dict(
        start=time.time(),
        settings={key: asdict(v) for key, v in choices.items()},
        warmup={},
        runs=[],
        resources={},
    )
    scales = jnp.asarray(log["scales"])[:6]
    for i, y in enumerate(x[:6]):
        host = prepare(y)
        if i == 0:
            for key, fn in call.items():
                result, t = consume(y, host, fn)
                check(result)
                trace["warmup"][key] = dict(
                    t, max_rss_KiB=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
                )
                del result
                # Quiet launches have data-dependent geometry, so a full-grid
                # resource query would describe the fallback only.
                resources = (
                    []
                    if choices[key].quiet_prefix or choices[key].save_windows
                    else [gpu_resources(choices[key], 4, 8 * len(k), p) for p in range(4)]
                )
                trace["resources"][key] = jax.tree.map(int, resources)
                snapshot(out, log)
                print(tag, "setup", key, t["evolution_s"], flush=True)
        at = {}
        for key in order(i, tuple(call)):
            got, clock = consume(y, host, call[key])
            check(got)
            ref = reference[i]
            jac = got.pop("jac")
            g = got["grad"][:, :6] * scales
            base = ref["grad"][:, :6] * scales
            shift = jnp.linalg.norm(g - base, axis=-1) / jnp.maximum(
                jnp.linalg.norm(base, axis=-1), 1.0e-9
            )
            delta = got["parts"] - ref["parts"]
            jref = ref["jac"].reshape(6, 8, -1)
            residual = jnp.linalg.norm(jac.reshape(6, 8, -1) - jref, axis=-1) / jnp.linalg.norm(
                jref, axis=-1
            )
            if not bool(jnp.all(jnp.isfinite(residual))) or not bool(jnp.all(jnp.isfinite(shift))):
                raise ArithmeticError("Invalid normalized sensitivity comparison")
            info = dict(
                s=clock["evolution_s"],
                peak_MiB=clock["peak_bytes"] / 2**20,
                max_force_relative=float(jnp.max(shift)),
                max_spectrum_derivative_relative=float(jnp.max(residual)),
                max_loglike_change=float(abs(delta[:, :3].sum(-1)).max()),
                lowE_changes=int(jnp.sum(abs(delta[:, 2]) > 1e-9)),
                counter_changes=int(jnp.sum(jnp.any(got["stats"] != ref["stats"], axis=-1))),
                phase_counts=np.asarray(got["work"]).sum(axis=(0, 1)).tolist(),
                attempts=int(jnp.sum(got["stats"][..., 1])),
            )
            if "skipped" in got:
                info["skipped"] = np.asarray(got["skipped"]).sum(axis=(0, 1)).tolist()
            at[key] = info
            save(
                out,
                f"{tag}_{key}_{i:03d}",
                rows=y,
                recorded=recorded[i],
                secant=secant(y, got["c"], jac),
                **got,
            )
            del got, jac
        trace["runs"].append(at)
        snapshot(out, log)
        print(
            tag,
            "times",
            i + 1,
            {k: round(v["s"], 5) for k, v in at.items()},
            flush=True,
        )
    trace["end"] = time.time()
