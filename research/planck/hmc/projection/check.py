"""Compare reuse across two physical grids with the native ABCMB scan."""

import argparse
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np

from operator_table import contract, radial_grid, transform


def run(source):
    with np.load(source) as raw:
        z = {k: jnp.asarray(raw[k]) for k in raw.files}
    chi, measure, k = z["chi"], z["measure"], z["k"]
    assert jnp.all(jnp.diff(chi, axis=-1) < 0) and jnp.all(chi > 0) and jnp.all(jnp.diff(k) > 0)
    radial = jax.jit(radial_grid)
    multiply = jax.jit(contract)
    resample = jax.jit(jax.vmap(transform, in_axes=(0, 0, None, None, None)))
    # Keep one multipole per slab on CPU. The same table serves both inputs.
    fields, modes = resample(z["channels"], chi, k, chi[0], measure[0])
    args = (fields, modes, z["amplitude"], z["tilt"], z["pivot"])
    out = []
    build_s, contract_s = [], []
    for idx in z["indices"]:
        start = time.perf_counter()
        table = jax.block_until_ready(radial(idx[None], k, chi[0]))
        mid = time.perf_counter()
        out.append(jax.block_until_ready(multiply(table, *args)))
        end = time.perf_counter()
        build_s.append(mid - start)
        contract_s.append(end - mid)
    projected = np.concatenate(out, axis=-1)
    assert np.isfinite(projected).all()
    native = np.asarray(z["native"])
    # Normalize TE with the geometric mean of the autospectra near zeros.
    denom = native.copy()
    denom[:, 1] = np.sqrt(native[:, 0] * native[:, 2])
    diff = (projected - native) / denom
    return dict(device=jax.devices()[0].device_kind, jax=jax.__version__,
                modes=len(k), times=chi.shape[1], ell=z["ell"].tolist(),
                input=z["x"].tolist(), scale=(chi[:, 0] / chi[0, 0]).tolist(),
                max_abs_normalized=np.max(abs(diff), axis=-1).tolist(),
                normalized_difference=diff.tolist(),
                table_MiB_per_ell=float(table.nbytes / 2**20),
                warm_mean_table_s=float(np.mean(build_s[1:])),
                warm_mean_contraction_s=float(np.mean(contract_s[1:])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    opts = parser.parse_args()
    result = run(opts.source)
    opts.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(result["max_abs_normalized"])
