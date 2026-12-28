"""Compare the same physical positions, complete spectra, derivatives and scores."""

import argparse
import json
from pathlib import Path

import numpy as np


def data(folder):
    cfg = json.loads((folder/"summary.json").read_text())
    files = ["seed", *(f"matched_{i}_{j}" for i in range(2) for j in range(2))]
    arrays = {k: [] for k in ("x", "c", "jac", "parts", "force")}
    for key in files:
        with np.load(folder/(key+".npz")) as f:
            for label, parts in arrays.items():
                parts.append(f[label])
    joined = {k: np.concatenate(v, axis=1 if k == "jac" else 0) for k, v in arrays.items()}
    assert joined["x"].shape == (10, 27)
    assert joined["jac"].shape == (6, 10, 4, 2509)
    assert all(np.isfinite(v).all() for v in joined.values())
    return cfg, joined


def compare(trial, reference):
    cfg, a = data(trial)
    ref, b = data(reference)
    for key in ("names", "scale", "center", "grid", "modes", "transfer_modes", "output_times"):
        if ref[key] != cfg[key]:
            raise ValueError(f"Inconsistent physical setting {key}")
    np.testing.assert_allclose(a["x"], b["x"], rtol=0, atol=1.e-12)
    delta = a["parts"] - b["parts"]
    np.testing.assert_allclose(delta[:, 3], 0, rtol=0, atol=1.e-11)
    ll = delta[:, :3].sum(axis=1)
    fa, fb = (d["force"]*np.asarray(cfg["scale"]) for d in (a, b))

    def relative(x, y, axes):
        return np.linalg.norm(x-y, axis=axes)/np.linalg.norm(y, axis=axes)

    jac_error = relative(a["jac"], b["jac"], (-2, -1))
    force_error = relative(fa, fb, -1)
    ell = np.arange(2509)
    dc = (a["c"]-b["c"]) * (ell*(ell+1)/(2.*np.pi))
    return dict(
        input_max_abs=float(np.max(abs(a["x"]-b["x"]))),
        delta_loglike=ll.tolist(), max_abs=float(np.max(abs(ll))), centered_rms=float(np.std(ll)),
        max_abs_components=np.max(abs(delta[:, :3]), axis=0).tolist(),
        lowE_above_1e_10=int(np.sum(abs(delta[:, 2]) > 1.e-10)),
        max_delta_Dl_uK2=np.max(abs(dc), axis=(0, 2)).tolist(),
        relative_spectra_per_point=relative(a["c"], b["c"], (-2, -1)).tolist(),
        max_relative_jacobian_per_parameter=np.max(jac_error, axis=1).tolist(),
        relative_scaled_force_per_point=force_error.tolist(),
        max_abs_scaled_force_coordinate=float(np.max(abs(fa-fb))),
        max_abs_scaled_cosmological_force=np.max(abs(fa-fb)[:, :6], axis=0).tolist())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trial", type=Path)
    p.add_argument("reference", type=Path)
    args = p.parse_args()
    print(json.dumps(compare(args.trial, args.reference), allow_nan=False, indent=2))
