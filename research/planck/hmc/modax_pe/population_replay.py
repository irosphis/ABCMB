"""CPU validation of population indexing at 32 actual saved FP64 endpoints."""

import hashlib
import json
import argparse
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
from dynamics import amplitude_coordinates, coordinates
from target import build_target
from lowe_force import LowEForce
from foreground import triangular_root
from score import make_force, pullback
from modax_pe import pilot_bank
from modax_pe.pilot_metric import pilot, limit_curvature
from modax_pe.pilot_kicks import fixed_pullback, pilot_response
from modax_pe.response_basis import expand, verify
from modax_pe.paired import positions
from modax_pe.physical_run import PILOT_SHA


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "positions", "bank", "summary", "endpoints", "output"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    pin = "aadf6ef316867a30a7cecf290d3f948a532149aeee7217a349eed20d58f10470"
    data = args.data
    spec = json.loads((Path(__file__).parents[2] / "nuisance.json").read_text())
    names, center, scale, score, _ = build_target(data, spec)
    encode, decode = amplitude_coordinates(*coordinates(names, center, scale, spec), center, scale)
    guide = LowEForce.read(data, names)
    path = args.positions
    if (
        hashlib.sha256(path.read_bytes()).hexdigest() != PILOT_SHA
        or not jax.config.x64_enabled
        or jax.default_backend() != "cpu"
    ):
        raise ValueError("Use the original 384 positions with JAX CPU and x64")
    rows, base, eig, info = pilot(path, encode, names, 32)
    shift = jnp.asarray(encode(rows))
    rows = decode(shift)[0]
    s = json.loads(args.summary.read_text())
    s.update(
        chains=32,
        pilot=info,
        names=list(names),
        scales=np.asarray(scale).tolist(),
        center=np.asarray(center).tolist(),
    )
    arrays, meta = pilot_bank.for_population(args.bank, pin, s, rows, path, encode)
    c, jac = map(jnp.asarray, [arrays["c"], arrays["jac"]])
    parts, gx, gc = make_force(score, guide)(rows[:16], c)
    pilot_bank.check_scores(arrays, parts, pullback(gx, gc, jac), scale)
    root, curv = limit_curvature(shift[:16], base, c, jac, decode, score)
    root = np.asarray(triangular_root(root))
    basis, fit = expand(rows[:16], jac)
    verify(rows[:16], jac, basis, fit)
    if not np.isfinite(root).all() or np.linalg.matrix_rank(root) != 27:
        raise ArithmeticError("Invalid pilot geometry")
    d = [dict(np.load(args.endpoints / f"nominal_{i:03d}.npz")) for i in range(2)]
    x, sky, parts = map(lambda k: np.concatenate([r[k] for r in d]), ("rows", "c", "parts"))
    q = np.linalg.solve(root, (encode(x) - shift).T).T
    checks = {}
    for kind, template, origin in [
        ("fixed", pilot_response(jac), None),
        ("affine", basis, fit["center"]),
    ]:

        def run(i, origin=origin, template=template):
            physical = lambda z: decode(z + shift[i])
            kick = jax.jit(fixed_pullback(physical, score, guide, center=origin))
            return [np.asarray(f) for f in kick(q[i], root, sky[i], template)]

        p, ld, active, g = run(slice(None))
        halves = [run(slice(i, i + 16)) for i in (0, 16)]
        pd, ldd, rd, gd = [np.concatenate(t) for t in zip(*halves)]
        np.testing.assert_allclose(p, parts, rtol=0, atol=1e-8)
        np.testing.assert_allclose(x, active, rtol=0, atol=1e-10)
        for a, b in zip((p, ld, active, g), (pd, ldd, rd, gd)):
            np.testing.assert_allclose(a, b, rtol=0, atol=1e-9)
        checks[kind] = dict(
            score_error=float(np.max(abs(p - parts))),
            coordinate_error=float(np.max(abs(x - active))),
            force_grouping_error=float(np.max(abs(g - gd))),
            joint_score_grouping_error=float(np.max(abs(p - pd))),
        )
    report = dict(
        fixture_sha=PILOT_SHA,
        pilot_sha=pin,
        metric_samples=info["samples"],
        response_points=fit["points"],
        population=len(rows),
        positions=32,
        checks=checks,
    )
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
