"""Resolve one last-bit reversal discrepancy at the thermal/perturbation boundary."""

import argparse
from pathlib import Path
import json

import jax
import jax.numpy as jnp
import numpy as np

from atomic_rates import specialize
from boltzmann import prepare
from research.planck.hmc.operator.device.coefficients import Grid
from research.planck.hmc.operator.device.stages import interfaces
from . import mode_budget, thermal_device
from .pipeline import prepare_pairs
from .thermal_value_replay import FIELDS, KEYS


def worst(folder):
    """Find the maximum forward plus backward log ratio in the final block."""
    record = json.loads((folder / "summary.json").read_text())
    idx = record["blocks"] - 1
    with np.load(folder / "reverse.npz") as b, np.load(folder / f"block_{idx:04d}.npz") as f:
        i, j = np.unravel_index(np.argmax(abs(b["delta"] + f["delta"])), b["delta"].shape)
        if not i or not f["accepted"][i - 1, j]:
            raise ValueError("Need the original accepted spectrum inside this block")
        a = f["trial"][i - 1, 0, j, :6]
        y = b["trial"][i, 0, j, :6]
        np.testing.assert_array_equal(a, f["x"][i - 1, j, :6])
        q = np.flatnonzero(a != y)
        if len(q) != 1 or np.nextafter(a[q], y[q]) != y[q]:
            raise ValueError("Expected adjacent physical inputs in a single coordinate")
        k = int(q[0])
        return (
            a,
            y,
            k,
            dict(
                round=int(idx * record["block"] + i + 1),
                chain=int(j + 1),
                coordinate=record["names"][k],
                stream_sha256=record["stream_sha256"],
                original=a.tolist(),
                reversed=y.tolist(),
            ),
        )


def neighbourhood(a, b, k):
    """Both actual inputs, duplicates and four further one-ULP neighbours."""
    rows = np.repeat(a[None], 8, axis=0)
    rows[1::2] = b
    for i in (4, 6):
        rows[i, k] = np.nextafter(rows[i - 2, k], np.inf if a[k] > b[k] else -np.inf)
        rows[i + 1, k] = np.nextafter(rows[i - 1, k], -np.inf if a[k] > b[k] else np.inf)
    return rows


def metrics(x):
    x = np.asarray(x, dtype=np.float64).reshape(8, -1)
    np.testing.assert_array_equal(x[:2], x[2:4])
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite thermal state")
    d = x[1] - x[0]
    return dict(
        size=x.shape[1],
        changed=int(np.count_nonzero(d)),
        changed_after_fp32=int(
            np.count_nonzero(x[0].astype(np.float32) != x[1].astype(np.float32))
        ),
        max_abs=float(abs(d).max()),
        relative_l2=float(np.linalg.norm(d) / max(np.linalg.norm(x[0]), 1.0e-100)),
        max_abs_by_neighbour=np.max(abs(x - x[0]), axis=-1).tolist(),
    )


def probe(folder, dest, *, binary=False):
    a, b, k, report = worst(folder)
    if jax.default_backend() != "cpu" or not jax.config.x64_enabled:
        raise RuntimeError("Use a double-precision CPU process")
    rows = neighbourhood(a, b, k)
    model = specialize(
        prepare(
            jnp.asarray(rows[:2]),
            grid="sparse",
            node_design=mode_budget.DESIGN,
            implicit_jvp="shared",
            indexed_saves=True,
            compact_history=True,
            row_major=True,
            external_ode=True,
        )
    )
    encode, _ = interfaces(model.PE, Grid())
    pack = prepare_pairs(lambda y: y, encode)
    report["ulp_offsets"] = ((rows[:, k] - a[k]) / np.spacing(a[k])).tolist()
    cases = (("hydrogen", "hydrogen"), ("kvaerno3", False))
    if binary:
        cases = (("binary", "binary"),)
    for key, chemistry in cases:
        call = thermal_device.build(model, 8, parallel_saves=True, thermal_rodas=chemistry)
        raw = call(jnp.asarray(rows))
        physical, (z, _, _) = jax.block_until_ready(pack(raw))
        fields = {name: getattr(z[0], name) for name in FIELDS}
        fields.update(zip(KEYS, physical, strict=True))
        report[key] = {name: metrics(x) for name, x in fields.items()}
        print(
            key,
            [(name, r["changed_after_fp32"], r["max_abs"]) for name, r in report[key].items()],
            flush=True,
        )
        dest.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--binary", action="store_true", help="Replay only the binary hydrogen clock")
    args = p.parse_args()
    probe(args.folder, args.dest, binary=args.binary)
