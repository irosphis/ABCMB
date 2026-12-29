"""Compare the FP64 acceptance engines on synchronized groups of the same physical rows."""

import time
import jax
import jax.numpy as jnp
import numpy as np

from .measure import measured, save, snapshot


def compare(rows, score, options, log, solver, decode, prepare, direct, project, arrays):
    from research.planck.hmc.operator.device.binding import make_call
    from research.planck.hmc.operator.device.coefficients import Grid
    from .split_model import moving

    if options.endpoint_sky != "paired" or options.chain_groups not in (2, 4):
        raise ValueError("Use the two full-angle projections on even groups")
    info = log["value_check"] = dict(start=time.time(), cold={}, runs=[])
    pe = solver.model.PE
    cuda = make_call(pe, Grid(), 0, warp=True, evolution=solver.evolution)
    k = pe.k_axis_perturbations
    engines = {"cuda": jax.jit(cuda), "modax": jax.jit(direct)}
    native = moving(solver.model.SS, decode, False, factored=True, radial=None)
    # Take exactly the original analytic table and the same full FP64 angular maps.
    base = (arrays[0][:2], *arrays[1:])
    sky = {"linear": (jax.jit(native), base), "paired": (jax.jit(project), arrays)}
    loglike = jax.jit(score)
    groups = rows.reshape(options.chain_groups, -1, rows.shape[-1])

    @jax.jit
    def compare_history(a, b):
        return jnp.max(abs(a - b) / (1.0 + abs(a))), jnp.linalg.norm(a - b) / jnp.linalg.norm(a)

    for i in range(-1, len(groups)):
        point = groups[max(i, 0)]
        (physical, bg), prep_s = measured(prepare, point[:, :6])
        order = ("cuda", "modax") if i % 2 == 0 else ("modax", "cuda")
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
        largest, relative = compare_history(states["cuda"], states["modax"])
        if not bool(jnp.isfinite(largest) & jnp.isfinite(relative)):
            raise ArithmeticError("Nonfinite endpoint history")
        record.update(max_scaled=float(largest), relative_l2=float(relative))
        # Time optics on identical modax histories in alternating orders.
        labels = [("modax", "linear"), ("modax", "paired")]
        if i % 2:
            labels.reverse()
        labels.append(("cuda", "linear"))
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
        for left, right in (("cuda_linear", "modax_linear"), ("modax_linear", "modax_paired")):
            delta = result[right] - result[left]
            record[right + "_delta"] = delta.tolist()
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
