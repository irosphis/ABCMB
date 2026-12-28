"""Compare native and optional moving-grid projectors on common physical histories."""

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from common import fixture, measured, save, snapshot
from endpoint import Endpoint
from projection.angular import CorrectionGeometry, geometry
from projection.options import Projection
from projection.radial import projector, radial_data
from research.planck.hmc.operator.device.options import Evolution

CHOICES = {
    "native": Projection(),
    "local64": Projection("float64"),
    "local32": Projection("float32"),
    "delta": Projection(None, 1.),
    "eighth": Projection(None, .125),
    "mixed": Projection("float32", .125, "float32"),
    "mixed16": Projection("float32", .0625, "float32"),
    "extended": Projection("float32", .125, "float32", "extended"),
    "compact": Projection("float32", .125, "float32", "compact"),
}


def run(out, rate, evolution, points=None, forward_only=False):
    if (out/"summary.json").exists():
        raise FileExistsError(out)
    rows = fixture() if points is None else np.load(points)["rows"]
    if rows.ndim != 3 or rows.shape[-1] != 27 or len(rows) < 3:
        raise ValueError("Use at least three batches in physical parameter order")
    solver, setup = measured(Endpoint, jnp.asarray(rows[0, :, :6]), rate, evolution)
    ss = solver.model.SS
    dev = solver.gpu
    report = dict(device=dev.device_kind, jax=jax.__version__, setup_s=setup,
                  rate=rate, evolution=evolution.options(), passes={}, methods={})
    snapshot(out, report)
    radial = {None: solver.table}
    angles = {(None, "float64"): solver.angular,
              (1., "float64"): CorrectionGeometry(*solver.angular)}
    choices = tuple(CHOICES)
    for key, opt in CHOICES.items():
        item = opt.options()
        if opt.radial not in radial:
            radial[opt.radial], item["radial_setup_s"] = measured(radial_data, ss, opt.radial)
        pair = opt.fraction, opt.angular
        if pair not in angles:
            angles[pair], item["angle_setup_s"] = measured(
                lambda: geometry(ss, fraction=opt.fraction, precision=opt.angular))
        item.update(radial_MiB=sum(a.nbytes for a in radial[opt.radial])/2**20,
                    angular_MiB=sum(a.nbytes for a in angles[pair])/2**20)
        report["methods"][key] = item
    for diff in ([False] if forward_only else [False, True]):
        label = "dual" if diff else "primal"
        solver.bind(diff)
        evolve, _ = solver.stages[diff]
        projs = {}
        current = dict(batches=[], bindings={})
        report["passes"][label] = current
        for opt in CHOICES.values():
            pair = opt.radial, opt.support
            if pair not in projs:
                projs[pair], current["bindings"][str(pair)] = measured(projector, ss, diff, *pair)
        for i, x in enumerate(rows):
            (z, dz, dp), bg_s = measured(solver.background, jnp.asarray(x[:, :6]), diff)
            (pt, dpt, status), pe_s = measured(evolve, z, dz)
            stats = np.asarray(status)
            if np.any(stats[..., 0]) or np.any(stats[..., 3] != solver.samples):
                raise ArithmeticError("Invalid perturbation history")
            batch = dict(index=i, background_s=bg_s, evolution_s=pe_s, times={})
            for key in choices if i % 2 == 0 else choices[::-1]:
                opt = CHOICES[key]
                (c, jac), elapsed = measured(
                    projs[opt.radial, opt.support], radial[opt.radial], z, dz, dp, pt, dpt,
                    angles[opt.fraction, opt.angular])
                if c.devices() != {dev} or (diff and jac.devices() != {dev}):
                    raise RuntimeError("Unexpected spectrum device")
                data = dict(x=x, c=c)
                if diff:
                    data["jac"] = jac
                save(out, f"{key}_{label}_{i}", **data)
                batch["times"][key] = elapsed
            current["batches"].append(batch)
            report["peak_MiB"] = dev.memory_stats()["peak_bytes_in_use"]/2**20
            snapshot(out, report)
            print(label, i, {k: round(t, 5) for k, t in batch["times"].items()}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--points", type=Path)
    p.add_argument("--rate", type=int, default=512)
    p.add_argument("--forward-only", action="store_true")
    Evolution.arguments(p)
    args = p.parse_args()
    run(args.out, args.rate, Evolution.parse(args, p), args.points, args.forward_only)
