"""Compare the FP64 acceptance engines on synchronized groups of the same physical rows."""

import time
import jax
import jax.numpy as jnp
import numpy as np

from .measure import measured, save, snapshot


def two_calls(narrow, *, counters=False):
    """Apply an equal-physics half-width reader twice without crossing the host."""

    def run(*args):
        *physical, _k = args

        def halves(a):
            if a.ndim < 2 or a.shape[1] % 2:
                raise ValueError("Require paired mode batches")
            return a.reshape(a.shape[0], 2, -1, *a.shape[2:]).swapaxes(0, 1)

        count = 3 if counters else 2
        h, *diagnostics = jax.lax.map(lambda p: narrow(*p)[:count], tuple(map(halves, physical)))
        return (
            h.swapaxes(0, 1).reshape(h.shape[1], -1, *h.shape[3:]),
            *(x.reshape(-1, *x.shape[2:]) for x in diagnostics),
        )

    return run


def compare(
    rows, score, options, log, solver, decode, prepare, direct, project, arrays, *, narrow=None
):
    from research.planck.hmc.operator.device.binding import make_call
    from research.planck.hmc.operator.device.coefficients import Grid
    from projection import debye_pair
    from .split_model import moving

    if options.endpoint_sky != "paired" or options.chain_groups not in (2, 4):
        raise ValueError("Use the two full-angle projections on even groups")
    info = log["value_check"] = dict(start=time.time(), cold={}, runs=[])
    pe = solver.model.PE
    cuda = make_call(pe, Grid(), 0, warp=True, evolution=solver.evolution)
    k = pe.k_axis_perturbations
    engines = {"cuda": jax.jit(cuda), "modax": jax.jit(direct)}
    if narrow is not None:
        engines["half"] = jax.jit(two_calls(narrow))
    native = moving(solver.model.SS, decode, False, factored=True, radial=None)
    # Take exactly the original analytic table and the same full FP64 angular maps.
    base = (arrays[0][:2], *arrays[1:])
    # Run the same degree-18 polynomial with two memory layouts. Pay
    # for the device transpose once outside all timed projection calls.
    blocked = moving(solver.model.SS, decode, False, factored=True, radial="packed64")
    (*table, coefficients), *remaining = arrays
    tiles, info["pack_s"] = measured(jax.jit(debye_pair.pack), coefficients)
    packed = ((*table, tiles), *remaining)
    sky = {
        "linear": (jax.jit(native), base),
        "paired": (jax.jit(project), arrays),
        "packed": (jax.jit(blocked), packed),
    }
    loglike = jax.jit(score)
    groups = rows.reshape(log.get("value_groups", options.chain_groups), -1, rows.shape[-1])

    @jax.jit
    def compare_history(a, b):
        return jnp.max(abs(a - b) / (1.0 + abs(a))), jnp.linalg.norm(a - b) / jnp.linalg.norm(a)

    for i in range(-1, len(groups)):
        point = groups[max(i, 0)]
        (physical, bg), prep_s = measured(prepare, point[:, :6])
        order = tuple(engines) if i % 2 == 0 else tuple(reversed(engines))
        record = dict(prep_s=prep_s, order=list(order))
        states = {}
        counts = {}
        for name in order:
            (states[name], counts[name]), record[name + "_s"] = measured(
                engines[name], *physical, k
            )
            status = np.asarray(counts[name])
            if np.any(status[..., 0] != 0) or np.any(status[..., 3] != solver.samples):
                raise ArithmeticError(f"Incomplete {name} endpoint")
        if narrow is not None:
            largest, relative = compare_history(states["half"], states["modax"])
            record["width_max_scaled"], record["width_relative_l2"] = (
                float(largest),
                float(relative),
            )
            record["width_changed_counters"] = int(
                np.count_nonzero(np.asarray(counts["half"]) != np.asarray(counts["modax"]))
            )
            if not bool(jnp.isfinite(largest) & jnp.isfinite(relative)):
                raise ArithmeticError("Nonfinite half-width endpoint history")
            record["width_identical"] = (
                float(largest) == 0.0 and not record["width_changed_counters"]
            )
        largest, relative = compare_history(states["cuda"], states["modax"])
        if not bool(jnp.isfinite(largest) & jnp.isfinite(relative)):
            raise ArithmeticError("Nonfinite endpoint history")
        record.update(max_scaled=float(largest), relative_l2=float(relative))
        # Time optics on identical modax histories in alternating orders.
        labels = [("modax", name) for name in ("linear", "paired", "packed")]
        if i % 2:
            labels.reverse()
        labels.append(("cuda", "linear"))
        if narrow is not None:
            labels.append(("half", "linear"))
        result = {}
        for engine, name in labels:
            call, context = sky[name]
            key = engine + "_" + name
            (c, _), record[key + "_s"] = measured(call, states[engine], physical[-1], bg, context)
            parts, record[key + "_score_s"] = measured(loglike, point, c)
            if not bool(jnp.isfinite(c).all() & jnp.isfinite(parts).all()):
                raise ArithmeticError("Nonfinite FP64 sky or posterior")
            result[key] = np.asarray(parts)
            if i >= 0:
                save(
                    options.out,
                    f"value_{key}_{i:02d}",
                    rows=point,
                    c=c,
                    parts=parts,
                    stats=counts[engine],
                )
        for left, right in (
            ("cuda_linear", "modax_linear"),
            ("modax_linear", "modax_paired"),
            ("modax_paired", "modax_packed"),
        ):
            delta = result[right] - result[left]
            record[right + "_delta"] = delta.tolist()
        if narrow is not None:
            record["width_delta"] = (result["modax_linear"] - result["half_linear"]).tolist()
        if i < 0:
            info["cold"] = record
        else:
            info["runs"].append(record)
            print(
                "FP64 value comparison",
                i,
                {k: round(v, 4) for k, v in record.items() if k.endswith("_s")},
                flush=True,
            )
        snapshot(options.out, log)
    info["end"] = time.time()
    snapshot(options.out, log)
