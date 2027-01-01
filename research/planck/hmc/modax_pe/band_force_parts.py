"""Separate the effect of a changed sky from that of a changed spectral Jacobian."""

import argparse
import json
from pathlib import Path

import numpy as np


def attribute(a, b, scale):
    """Symmetric product rule for g = q + J.T @ d, one independent sky per row."""

    def pull(jac, grad):
        return np.einsum("dijk,ijk->id", jac, grad)

    q0, j0, d0 = a
    q1, j1, d1 = b
    change = (q1 - q0 + pull(j1, d1) - pull(j0, d0)) * scale
    sky = (q1 - q0 + 0.5 * pull(j1 + j0, d1 - d0)) * scale
    derivative = 0.5 * pull(j1 - j0, d1 + d0) * scale
    np.testing.assert_allclose(change, sky + derivative, rtol=1e-10, atol=1e-10)
    return change, sky, derivative


def summary(a, b, scale):
    total, sky, columns = attribute(a, b, scale)

    def norms(x):
        return np.linalg.norm(x, axis=1).tolist()

    def energy(x):
        return float((x**2).sum())

    return dict(
        scaled_norms=dict(total=norms(total), sky=norms(sky), columns=norms(columns)),
        mean_squared_norms=dict(
            total=energy(total) / len(total),
            sky=energy(sky) / len(total),
            columns=energy(columns) / len(total),
            cross=2 * float((sky * columns).sum()) / len(total),
        ),
        rms_per_coordinate=dict(
            total=np.mean(total**2, 0) ** 0.5,
            sky=np.mean(sky**2, 0) ** 0.5,
            columns=np.mean(columns**2, 0) ** 0.5,
        ),
    )


def run(data, out, old, reference):
    from score import make_force, pullback
    from target import build_target

    spec = json.loads((Path(__file__).parents[2] / "nuisance.json").read_text())
    names, _, scales, score, _ = build_target(data, spec)
    force = make_force(score)
    live = out / "band-force"
    logs = json.loads((live / "summary.json").read_text())
    if logs["names"] != names or logs["smooth_terms"] != [0, 1, 3]:
        raise ValueError("Unexpected target or parameter order")
    np.testing.assert_array_equal(scales, logs["scales"])
    rows = np.load(live / "dual_000.npz", allow_pickle=False)["rows"]
    responses = {}
    checks = {}
    for name, path, key, jacname in [
        ("fp64", reference, "full", "columns_full"),
        ("previous", old / "pipelinesingle", "dual", "columns"),
        ("columns", live, "dual", None),
    ]:
        if jacname:
            jac = np.concatenate(
                [np.load(path / f"{jacname}_{k}.npz", allow_pickle=False)["jac"] for k in (0, 4)],
                axis=1,
            )
        else:
            jac = np.load(path / "columns.npz", allow_pickle=False)["jac"]
        if jac.shape != (6, 8, 4, 2509) or not np.isfinite(jac).all():
            raise ValueError("Missing physical directions")
        with np.load(path / f"{key}_000.npz", allow_pickle=False) as block:
            np.testing.assert_array_equal(rows, block["rows"])
            parts, gx, gc = force(rows, block["c"])
            g = np.asarray(pullback(gx, gc, jac))
            dscore = float(np.max(abs(np.asarray(parts) - block["parts"])))
            dgrad = float(np.max(abs(g - block["grad"]) * scales))
            if max(dscore, dgrad) > 1e-7:
                raise ValueError(f"Could not reproduce {name} contractions: {dscore}, {dgrad}")
            checks[name] = dict(max_score=dscore, max_scaled_gradient=dgrad)
            responses[name] = np.asarray(gx)[:, :6], jac, np.asarray(gc)
    result = dict(
        positions=len(rows),
        first_group=True,
        names=names[:6],
        scales=scales[:6].tolist(),
        checks=checks,
    )
    for i, j in (("fp64", "columns"), ("fp64", "previous"), ("previous", "columns")):
        result[i + "_to_" + j] = summary(responses[i], responses[j], scales[:6])
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "out", "old", "reference", "report"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    result = run(a.data, a.out, a.old, a.reference)
    a.report.write_text(
        json.dumps(result, default=lambda v: v.tolist(), indent=2, allow_nan=False) + "\n"
    )
    print(result["fp64_to_columns"]["mean_squared_norms"])
