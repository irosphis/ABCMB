"""Check high-wavenumber, pre-lensing powers from a physical two-sky wave capture."""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from . import shared_sky, wave_sum
from .source_product import PRODUCTS


def check(path):
    with np.load(path, allow_pickle=False) as data:
        d = {k: jnp.asarray(data[k]) for k in data.files}
    if not jax.config.x64_enabled or jax.default_backend() != "cpu":
        raise ValueError("Use the double precision CPU backend for the host check")
    values = json.loads(Path(__file__).with_name("wave-seeds.json").read_text())
    ss = SimpleNamespace(
        k_axis_transfer=d["k"],
        k_node_matrix=d["m"],
        scale_pol=d["pol"],
        k_pivot=values["k_pivot"],
        lensing_ells_indices=d["idx"],
        use_bessel_tables=True,
        ksets=True,
    )
    params = {k: jnp.asarray(values[k]) for k in ("A_s", "n_s")}
    w = wave_sum.weights(ss, d["s"], None, params, None, 128)
    schedule = shared_sky.Schedule(bounded=True, reduce_waves=True)
    blocks, cache = shared_sky.build(
        ss, d["chi"], d["measure"], schedule, dtype=jnp.float64, store_single=True
    )
    result = dict(jax=jax.__version__, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    for key, product in PRODUCTS.items():

        def evaluate(table, x, scales, weights):
            return shared_sky.apply(
                ss, table, blocks, schedule, x, scales, None, quadrature=weights, product=product
            )

        args = (cache, d["fields"][:1], d["s"], w)
        run = jax.jit(evaluate).lower(*args).compile()
        value = np.asarray(run(*args))[0]
        if not np.isfinite(value).all() or value.shape != (2, 3, 130):
            raise ArithmeticError("Invalid high-wave spectrum")
        if key == "batch":
            control = value
        rel = np.linalg.norm(value - control, axis=-1) / np.linalg.norm(control, axis=-1)
        result[key] = dict(
            relative_l2=rel.tolist(), temp_bytes=run.memory_analysis().temp_size_in_bytes
        )
        print(key, rel.max(), result[key]["temp_bytes"], flush=True)
        del run
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("wave", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    a.output.write_text(json.dumps(check(a.wave), indent=2, allow_nan=False) + "\n")
