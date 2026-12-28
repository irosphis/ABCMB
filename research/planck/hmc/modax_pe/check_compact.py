"""Compare the reconstructed fields and their four JVPs at every physical knot."""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from modax_pe.compact import compress, reconstruct


def check(source, rate):
    rebuild = reconstruct()

    def single(t, params, fields):
        return jnp.stack(rebuild(t, params, fields))

    def roundtrip(x):
        u, p = compress(x, rate)
        t = (jnp.arange(x.shape[1], dtype=x.dtype) - 3) / rate - 20.0
        expanded = jnp.pad(p, ((0, 0), (3, 0)))
        return jax.vmap(jax.vmap(single, (0, None, 0)), (None, 0, 0))(t, expanded, u)

    @jax.jit
    def all_columns(x):
        ref = x[..., :60]
        val, dots = jax.vmap(lambda d: jax.jvp(roundtrip, (x[0],), (d,)), out_axes=(None, 0))(x[1:])
        err = jnp.concatenate((val[None], dots)) - ref
        per_field = jnp.max(abs(err) / (1.0 + abs(ref)), axis=(1, 2))
        return per_field, jnp.sqrt((err**2).sum(axis=(1, 2, 3)) / (ref**2).sum(axis=(1, 2, 3)))

    errors, relative = jax.device_get(all_columns(jnp.asarray(source)))
    if not np.isfinite(errors).all():
        raise ArithmeticError("Nonfinite compact coefficients")
    return {
        "shape": list(source.shape),
        "max_scaled": errors.max(1).tolist(),
        "worst_column": errors.argmax(1).tolist(),
        "relative_l2": relative.tolist(),
        "by_column": errors.tolist(),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("--rate", type=int, default=512)
    args = p.parse_args()
    result = check(np.load(args.input)["table"], args.rate)
    args.report.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(result["max_scaled"], result["worst_column"], result["relative_l2"])
