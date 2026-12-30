"""Evaluate a fixed pilot pullback on saved physical skies in a CPU process."""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from dynamics import amplitude_coordinates, coordinates
from lowe_force import LowEForce
from target import build_target

from .pilot_kicks import fixed_pullback, pilot_response
from .split_hmc import probe


def summarize(reference, candidate):
    if reference.ndim != 2 or reference.shape != candidate.shape or reference.shape[-1] != 27:
        raise ValueError("Require one reference and candidate residual per physical row")
    result = {}
    for name, a, b in (
        ("dynamical", 0, 4),
        ("primordial", 4, 6),
        ("calibration", 6, 9),
        ("active", 0, 9),
    ):
        x, y = reference[:, a:b], candidate[:, a:b]

        def rms(v):
            return float(np.sqrt(np.mean(np.square(v).sum(axis=1))))

        den = np.linalg.norm(x) * np.linalg.norm(y)
        if not np.all(np.isfinite([x, y])) or not den > 0:
            raise ValueError("Invalid residuals for " + name)
        result[name] = dict(
            reference_rms=rms(x),
            candidate_rms=rms(y),
            error_rms=rms(x - y),
            cosine=float(np.sum(x * y) / den),
            max_abs=float(np.max(abs(x - y))),
        )
    return result


def evaluate(folder, data, *, discard, linear=False):
    if jax.default_backend() != "cpu" or not jax.config.x64_enabled:
        raise ValueError("Run in a separate CPU process with x64 enabled")
    log = json.loads((folder / "summary.json").read_text())
    pilot = bool(log.get("pilot_kicks"))
    if (
        log.get("integrator") != "split"
        or log.get("inner_steps", 1) != 1
        or log.get("tau_kick")
        or not log.get("amplitude")
        or log["completed"] != log["block"] * log["blocks"]
        or not 0 <= discard < log["completed"]
        or discard % log["block"]
        or log["endpoint_lowE"] != "SimAll table"
    ):
        raise ValueError("Require a complete physical pilot or four-direction midpoint run")
    spec = json.loads((Path(__file__).parents[2] / "nuisance.json").read_text())
    names, center, scale, score, _ = build_target(data, spec)
    if list(names) != log["names"]:
        raise ValueError("Nuisance or cosmology coordinate order changed")
    if log["lowE_force"] not in ("one-bin secant", "omitted"):
        raise ValueError("Unknown lowE proposal force")
    guide = LowEForce.read(data, names) if log["lowE_force"] == "one-bin secant" else None
    _, decode = amplitude_coordinates(*coordinates(names, center, scale, spec), center, scale)
    with np.load(folder / "metric.npz", allow_pickle=False) as f:
        root, origin, shift = (f[k] for k in ("root", "origin", "shift"))

    def physical(q):
        return decode(q + shift)

    columns, pilots = [], []
    for path in sorted(folder.glob("columns_*.npz")):
        with np.load(path, allow_pickle=False) as f:
            columns.append(f["jac"])
            pilots.append(f["rows"])
    jac = np.concatenate(columns, axis=1)
    points = log["response_points"] if pilot else log["chains"]
    if jac.shape != (6, points, 4, 2509):
        raise ValueError("Incomplete pilot sky derivatives")
    basis = log.get("linear_response")
    if pilot and linear and not basis:
        raise ValueError("Replay the actual endpoint proposal without changing its force")
    center = None
    if linear or basis:
        from .response_basis import expand, verify

        sampled = np.concatenate(pilots)
        if pilot:
            with np.load(folder / "initial.npz", allow_pickle=False) as f:
                response = f["template"]
            verify(sampled, jac, response, basis)
        else:
            response, basis = expand(sampled, jac)
        center = basis["center"]
    else:
        response = pilot_response(jnp.asarray(jac))
        if pilot:
            with np.load(folder / "initial.npz", allow_pickle=False) as f:
                np.testing.assert_allclose(response, f["template"], rtol=5.0e-13, atol=1.0e-11)
                response = jnp.asarray(f["template"])
    response = jnp.asarray(response)
    kick = jax.jit(fixed_pullback(physical, score, guide, center=center))
    values = []
    max_score = 0.0
    max_foreground = 0.0
    checks = 0
    for i in range(discard // log["block"], log["blocks"]):
        with np.load(folder / f"block_{i:04d}.npz", allow_pickle=False) as f:
            d = dict(f)
        with np.load(folder / f"sky_{i:04d}.npz", allow_pickle=False) as f:
            skies = f["c"]
        for s in range(log["steps"]):
            pos = d["position"][0, s]
            query = probe(pos) if log.get("kick_scale") else pos
            parts, ld, rows, g = kick(query, root, skies[s], response)
            np.testing.assert_allclose(rows, d["trial"][0, s], atol=1.0e-9, rtol=0)
            np.testing.assert_allclose(ld, d["ld"][0, s], atol=1.0e-9, rtol=0)
            np.testing.assert_allclose(parts, d["parts"][0, s], atol=1.0e-8, rtol=0)
            max_score = max(max_score, float(np.max(abs(np.asarray(parts) - d["parts"][0, s]))))
            values.append((d["force"][0, s] + pos - origin, np.asarray(g) + pos - origin))
        if pilot:
            # The last archived sky belongs to the state selected by MH before the
            # foreground draw. It is valid for both outcomes of that draw.
            y = d["z"][0]
            parts, _, _, g = kick(y, root, skies[-1], response)
            np.testing.assert_allclose(parts, d["retained"][0], atol=1.0e-8, rtol=0)
            err = float(np.max(abs(np.asarray(g) - d["fg_force"][0])))
            max_foreground = max(max_foreground, err)
            checks += len(y)
    ref, approx = np.moveaxis(np.asarray(values), 1, 0).reshape(2, -1, 27)
    stats = summarize(ref, approx)
    if pilot and max(max_foreground, stats["active"]["max_abs"]) > 1.0e-7:
        raise ArithmeticError("Unexpected force difference on the archived endpoint skies")
    return dict(
        start_round=discard + 1,
        interval=log["block"],
        seed=log["seed"],
        pilot_points=points,
        measured_positions=len(ref),
        pilot_kicks=pilot,
        linear_response=basis,
        stream_sha256=log["stream_sha256"],
        max_score_error=max_score,
        foreground_checks=checks,
        max_foreground_force_error=max_foreground if checks else None,
        residuals=stats,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--discard", type=int, default=0)
    p.add_argument(
        "--linear-response",
        action="store_true",
        help="Probe an affine response on archived midpoint orbits",
    )
    args = p.parse_args()
    result = evaluate(args.folder, args.data, discard=args.discard, linear=args.linear_response)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(result["residuals"]["active"])
