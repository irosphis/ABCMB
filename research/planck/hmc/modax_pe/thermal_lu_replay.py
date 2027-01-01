"""Time paired, synchronized FP64 background histories and check perturbation inputs."""

import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import time

import jax
import jax.numpy as jnp
import numpy as np
from atomic_rates import specialize
from boltzmann import prepare, stages
from research.planck.hmc.operator.device.coefficients import Grid
from research.planck.hmc.operator.device.stages import interfaces

from .saha import activate
from .saha_replay import discrepancies
from .thermal_lu import inline_lu
from .thermal_value_replay import KEYS, rows
from .thermal_values import producer


KINETICS = ("rodas", "hydrogen", "binary")


def programs(model, schedule):
    if schedule in ("native", "opacity"):
        return tuple(producer(model, schedule, thermal_lu=use) for use in (False, True))
    if schedule == "stages":
        return tuple(
            producer(model, "opacity", thermal_lu=True, unroll_stages=arm) for arm in (False, True)
        )
    if schedule == "saves":
        return tuple(
            producer(model, "opacity", thermal_lu=True, parallel_saves=arm) for arm in (False, True)
        )
    if schedule in ("forward", *KINETICS):
        from .thermal_dense import parallel_output

        panel = activate(model)
        if schedule in KINETICS:
            from .thermal_rodas import HydrogenRodas, RodasChemistry

            from .thermal_clock import ClockedChemistry

            chem = {
                "hydrogen": HydrogenRodas,
                "rodas": RodasChemistry,
                "binary": ClockedChemistry,
            }[schedule]
            candidate = parallel_output(panel, chemistry=chem)
        else:
            candidate = parallel_output(panel)
        return tuple(
            stages(
                m,
                map_recombination=True,
                late_tau=True,
                integral_order=4,
                external_ode=True,
                parallel_phases=batch,
            )[1][0]
            for m, batch in ((panel, False), (candidate, schedule == "forward"))
        )
    if schedule != "tangents":
        raise ValueError("Unknown thermal replay")
    panel = activate(model)
    return tuple(
        stages(m, map_recombination=True, late_tau=True, integral_order=4, external_ode=True)[1][0]
        for m in (panel, inline_lu(panel))
    )


def measure(fn, inputs, diff):
    start = time.perf_counter()
    output = jax.block_until_ready(fn(inputs, diff))
    return output, time.perf_counter() - start


def compare_pair(errors, encode, left, right):
    def fields(output):
        primal, tangent, _ = output
        packed = jax.block_until_ready(encode(primal, tangent))
        return (primal, tangent, *packed)

    for k, a, b in zip(("primal", "tangents", *KEYS), fields(left), fields(right), strict=True):
        if a is None and b is None:
            continue
        delta = discrepancies(a, b)
        record = errors.setdefault(k, dict(size=0, changed=0, scaled=0.0))
        for q in ("size", "changed"):
            record[q] += delta[q]
        record["scaled"] = max(record["scaled"], delta["scaled"])
        if k == "cuts":
            x, y = map(np.asarray, (a, b))
            record["max_abs"] = max(record.get("max_abs", 0.0), float(np.max(abs(x - y))))
            record["activation_changes"] = record.get("activation_changes", 0) + int(
                ((x == 1) != (y == 1)).sum()
            )


def run(path, schedule, target):
    if jax.default_backend() != "cpu" or not jax.config.x64_enabled:
        raise ValueError("The host timing study uses CPU and FP64")
    inputs, source = rows(path)
    from . import mode_budget

    model = specialize(
        prepare(
            jnp.asarray(inputs[0]),
            grid="sparse",
            node_design=mode_budget.DESIGN if schedule in KINETICS else None,
            implicit_jvp="shared",
            indexed_saves=True,
            compact_history=True,
            row_major=True,
            external_ode=True,
        )
    )
    functions = programs(model, schedule)
    encode, _ = interfaces(model.PE, Grid())
    diff = schedule in ("tangents", "forward", *KINETICS)
    report = dict(
        schedule=schedule,
        pairs=len(inputs),
        stream_sha256=source,
        input_sha256=hashlib.sha256(inputs.tobytes()).hexdigest(),
        cpu=platform.machine(),
        versions={key: version(key) for key in ("jax", "jaxlib", "diffrax", "lineax", "hyrexy")},
        programs=["thermal_lu", "parallel_saves" if schedule == "saves" else "unroll_stages"]
        if schedule in ("saves", "stages")
        else ["mapped_response", "parallel_hermite_response"]
        if schedule == "forward"
        else [
            "mapped_response",
            {
                "rodas": "mapped_rodas5p_response",
                "hydrogen": "hydrogen_rodas5p_response",
                "binary": "binary_hydrogen_rodas5p_response",
            }[schedule],
        ]
        if schedule in KINETICS
        else ["control", "thermal_lu"],
        order="ABBA then BAAB, alternating",
        first_s=[],
        errors={},
        trials_s=[],
    )
    for fn in functions:
        _, duration = measure(fn, jax.block_until_ready(jnp.asarray(inputs[0])), diff)
        print("First", schedule, duration, flush=True)
        report["first_s"].append(duration)
    for i, pair in enumerate(inputs):
        x = jax.block_until_ready(jnp.asarray(pair))
        order = (1, 0, 0, 1) if i % 2 else (0, 1, 1, 0)
        outputs = [None, None]
        trial = [[], []]
        for j in order:
            outputs[j], elapsed = measure(functions[j], x, diff)
            trial[j].append(elapsed)
        if schedule in KINETICS:
            from .thermal_columns import audit

            audit(report["errors"], encode, *outputs)
        else:
            compare_pair(report["errors"], encode, *outputs)
        report["trials_s"].append(trial)
        if i == 0 or (i + 1) % 12 == 0:
            print("Checked", i + 1, flush=True)
    times = np.mean(report["trials_s"], axis=-1)
    ratios = times[:, 0] / times[:, 1]
    rng = np.random.default_rng(20519)
    resamples = rng.choice(ratios, size=(4096, len(inputs)), replace=True)
    report["warm"] = dict(
        medians_s=np.median(times, axis=0).tolist(),
        mean_s=times.mean(axis=0).tolist(),
        paired_median=float(np.median(ratios)),
        faster_pairs=int(np.sum(ratios > 1.0)),
        bootstrap_95=np.quantile(np.median(resamples, axis=1), [0.025, 0.975]).tolist(),
    )
    if schedule == "binary":
        from .thermal_columns import secants

        indices = [0, len(inputs) // 2, len(inputs) - 1]
        report["directional_pairs"] = indices
        report["directional"] = {
            name: secants(fn, inputs[indices], encode)
            for name, fn in zip(report["programs"], functions, strict=True)
        }
    target.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    print(report["warm"], report["errors"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument(
        "schedule",
        choices=("native", "opacity", "tangents", "saves", "stages", "forward", *KINETICS),
    )
    p.add_argument("output", type=Path)
    options = p.parse_args()
    run(options.input, options.schedule, options.output)
