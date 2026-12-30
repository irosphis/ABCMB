"""Compile physical propagation, projection and the Planck pullback as one JAX call."""

import time

import jax
import jax.numpy as jnp
import numpy as np

from . import pipeline
from .measure import measured, save


def bind(prepare, integrate, project, score, *, dual, samples=500):
    """Return a device function consuming packed thermal inputs and fixed geometry.

    The external CPU producer can fill the next batch before this function
    returns. The dense history and spectral columns never leave this call.
    """

    @jax.jit
    def solve(rows, thermal, arrays):
        physical, background = prepare(thermal)
        h, status, _ = integrate(*physical)
        c, jac = project(h, physical[-1], background, arrays)
        if (jac is None) == dual or c.shape[0] != rows.shape[0]:
            raise ValueError("Mismatched physical derivative layout")
        parts, force = score(rows, c, jac)
        if parts.shape != (len(rows), 4) or (force is None) == dual:
            raise ValueError("Mismatched Planck output layout")
        ok = jnp.all((status[..., 0] == 0) & (status[..., 3] == samples), axis=-1)
        ok &= jnp.all(jnp.isfinite(c).reshape(len(rows), -1), axis=1)
        ok &= jnp.all(jnp.isfinite(parts), axis=1)
        if dual:
            if force.shape != rows.shape or jac.shape != (6, *c.shape):
                raise ValueError("Expected the complete six-column physical pullback")
            ok &= jnp.all(jnp.isfinite(force), axis=1)
        result = dict(c=c, parts=parts, stats=status, valid=ok)
        if dual:
            result["grad"] = force
        return result

    return solve


def check(rows, separate, fused):
    """Check each component and the individual physical derivatives at fixed inputs."""
    if not np.all(np.asarray(fused["valid"])):
        raise ArithmeticError("Invalid mode, sky, likelihood or score")
    delta = {}
    for key in ("c", "parts", "stats", "grad"):
        if key not in fused and key not in separate:
            continue
        a, b = map(np.asarray, (separate[key], fused[key]))
        if a.shape != b.shape or len(b) != len(rows) or not np.isfinite(b).all():
            raise ValueError("Inconsistent fused score results")
        if key == "stats":
            delta["changed_mode_counters"] = int(np.any(a != b, axis=-1).sum())
        else:
            delta[key] = float(abs(a - b).max())
        if key == "parts":
            if a.shape[1] != 4:
                raise ValueError("Missing Plik, Commander, SimAll or prior")
            delta["component_max"] = np.max(abs(a - b), axis=0).tolist()
            delta["lowe_changes"] = int(np.count_nonzero(abs(a[:, 2] - b[:, 2]) > 1.0e-9))
        if key == "grad":
            delta["gradient_relative_l2"] = float(
                np.linalg.norm(a - b) / max(np.linalg.norm(a), 1.0e-30)
            )
    return delta


def run(rows, separate, host, solve, arrays, device, *, out=None, label=None, recorded=None):
    """Compile once and overlap the same thermal worker with synchronized device calls."""
    if len(rows) != len(separate) or len(rows) < 2:
        raise ValueError("Require a complete staged reference for every row")

    if out is not None and (
        label not in ("dual", "value")
        or recorded is None
        or np.shape(recorded) != (*np.shape(rows)[:2], 3)
    ):
        raise ValueError("Missing integrated sky metadata")

    def submit(x, packed):
        result, elapsed = measured(solve, jax.device_put(x, device), packed, arrays)
        if any(a.devices() != {device} for a in result.values()):
            raise RuntimeError("Expected every fused result on the physical accelerator")
        return result, dict(call_s=elapsed)

    start = time.time()
    first, meta = submit(rows[0], host(rows[0]))
    cold = check(rows[0], separate[0], first)
    del first
    warm = time.time()
    results, times = pipeline.stream(rows, host, submit, overlap=True)
    end = time.time()
    comparisons = [check(x, a, b) for x, a, b in zip(rows, separate, results, strict=True)]
    if out is not None:
        for i, (x, anchor, answer) in enumerate(zip(rows, recorded, results, strict=True)):
            save(out, f"integrated_{label}_{i:03d}", rows=x, recorded=anchor, **answer)
    return dict(
        start=start,
        first_s=meta["call_s"],
        first_check=cold,
        warm=warm,
        end=end,
        overlap=times,
        comparisons=comparisons,
    )
