"""Compare the two observation maps on the same complete two-row CPU history."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from boltzmann import stages
from research.planck.hmc.operator.device.coefficients import Grid
from research.planck.hmc.operator.device.stages import interfaces

from . import source_response, source_tiles
from .measure import digest
from .saha import activate
from .source_replay import setup


def run(inputs, history):
    if not jax.config.x64_enabled or jax.default_backend() != "cpu":
        raise ValueError("Use the FP64 CPU replay environment")
    with np.load(inputs, allow_pickle=False) as f:
        rows = jnp.asarray(f["rows"][:, :6])
        waves = jnp.asarray(f["k"])
        old_times, old_cuts = f["saves"], f["cut"]
    model = setup(rows)
    np.testing.assert_array_equal(waves, model.PE.k_axis_perturbations)
    native = stages(
        activate(model), map_recombination=True, late_tau=True, integral_order=4, external_ode=True
    )[1][0]
    z, dz, _ = native(rows, True)
    encode, _ = interfaces(model.PE, Grid())
    _, _, cut, _, times = jax.block_until_ready(encode(z, dz))
    np.testing.assert_array_equal(old_cuts, cut)
    np.testing.assert_allclose(old_times, times, atol=1e-8, rtol=1e-9)
    with np.load(history, allow_pickle=False) as f:
        h = jnp.asarray(f["h"])
        if h.shape != (5, 2, 200, 500, 25) or not np.isfinite(h).all() or np.any(f["status"][..., 0]):
            raise ValueError("Use two complete valid 200-mode histories")
    source, _ = source_response.build(model)
    calls = {
        "native": (jax.jit(source_tiles.emitter(model.PE, model.SS)), (h, times, waves, z, dz)),
        "reduced": (jax.jit(source), (h, times, z, dz, cut)),
    }
    report = dict(
        jax=jax.__version__, abcmb_inputs=digest(rows), history_sha256=digest(h),
        versions={k: version(k) for k in ("numpy", "jaxlib", "hyrexy")},
        max_clock_difference=np.max(abs(old_times - times), axis=(1, 2)).tolist(),
        methods={},
    )
    values = {}
    for name, (fn, args) in calls.items():
        start = perf_counter()
        result = jax.block_until_ready(fn(*args))
        elapsed = perf_counter() - start
        memory = fn.lower(*args).compile().memory_analysis()
        values[name] = np.asarray(result)
        if not np.isfinite(values[name]).all():
            raise ArithmeticError("Nonfinite CMB source")
        report["methods"][name] = dict(
            first_s=elapsed, temporary_bytes=memory.temp_size_in_bytes, warm_s=[]
        )
    for i in range(3):
        for name in (tuple(calls) if i % 2 == 0 else tuple(reversed(calls))):
            fn, args = calls[name]
            start = perf_counter()
            result = jax.block_until_ready(fn(*args))
            report["methods"][name]["warm_s"].append(perf_counter() - start)
            np.testing.assert_array_equal(result, values[name])
    delta = values["reduced"] - values["native"]

    def norm(array):
        return np.sqrt(np.sum(array**2, axis=(1, 2, 3)))

    report["relative_l2"] = (norm(delta) / norm(values["native"])).tolist()
    report["absolute_max"] = np.max(abs(delta), axis=(1, 2, 3)).tolist()
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("inputs", "history", "report"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    data = run(args.inputs, args.history)
    args.report.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
