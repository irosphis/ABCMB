"""Compute effects of the two Bessel experiments on the small CPU test."""

import json
from pathlib import Path

import numpy as np

trials = np.load("attribution.npz")
raw = np.load("bessel-jvp.npz")
changed = np.load("quadrupole.npz")


def norm(x):
    return np.linalg.norm(x, axis=-1)


def rel(x, y):
    return (norm(x - y) / norm(y)).tolist()


def projection(series):
    a, b, c, d = series
    return rel(c, d)


def total(series):
    return rel(series[0], series[-1])


result = {"order": ["TT", "TE", "EE"], "steps": []}
before = raw["h_primal"]
np.testing.assert_array_equal(before, raw["omega_b_primal"])
after = changed["primal"]
result["primal_relative_l2"] = rel(after, before)
result["primal_relative_ell_2"] = ((after[:, 0] - before[:, 0]) / before[:, 0]).tolist()
result["max_abs_delta_ell_ge3"] = np.max(abs(after[:, 1:] - before[:, 1:]), axis=1).tolist()
for i, step in enumerate([5e-4, 2.5e-4]):
    k = "h_" + str(i)
    old, new = trials[k], changed[k]
    row = dict(
        step=step,
        default_vs_fd=total(old),
        direct_vs_fd=rel(raw["h"], old[-1]),
        series_vs_fd=total(new),
        projection_default=projection(old),
        projection_series=projection(new),
        ell_two_fraction=(abs(old[3, :, 0] - old[2, :, 0]) / norm(old[3] - old[2])).tolist(),
    )
    result["steps"].append(row)
    for label, val in row.items():
        if isinstance(val, list):
            print(step, label, np.round(np.asarray(val) * 100, 7))
print(
    "primal l2",
    result["primal_relative_l2"],
    "ell=2",
    result["primal_relative_ell_2"],
    result["max_abs_delta_ell_ge3"],
)
Path("radial-results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
