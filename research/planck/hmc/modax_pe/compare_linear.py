"""Account for the linear source and lensing maps on fresh physical solves."""

import argparse
import json
from pathlib import Path

import numpy as np

from .compare_disco import costs, records
from .compare_forces import forces


def evaluate(root, mode, *, skip=2):
    d = root / ("forces" + mode)
    log = json.loads((d / "summary.json").read_text())
    n = len(log["forwards"]) // 2
    if log["batch"] != 8 or log["name"] != mode or log["lens_reconstruction"] or n < skip + 1:
        raise ValueError("Unexpected optics settings or number of batches")
    scales = np.asarray(log["scales"])
    panels = log["panels"]
    out = dict(
        rows=n * 8,
        panels=panels,
        operator_bytes=log["operator_bytes"],
        factor_setup_s=log["factor_setup_s"],
        products_per_source_time=4 * sum((b - a) * (j - i) for a, b, i, j in panels),
    )
    for kind in ("value", "dual"):
        dual = kind == "dual"
        fields = ["c", "rows", "parts", "recorded", "stats"]
        if dual:
            fields += ["grad", "secant"]
        info = out[kind] = {}
        base = [("mixed" if dual else "value_mixed") + f"_{i:03d}" for i in range(n)]
        calls = log["calls" if dual else "forwards"]
        info["mixed"] = costs([calls[k] for k in base], skip)
        control = records(d, base, fields)
        scatter = (control["rows"] - control["rows"].mean(0)) / np.sqrt(n * 8 - 1)
        for name in ("channels", "linear") if mode == "double" else ("linear",):
            keys = [f"{kind}_{name}_{i:03d}" for i in range(n)]
            calc = records(d, keys, fields)
            for k in ("rows", "recorded", "stats"):
                np.testing.assert_array_equal(control[k], calc[k])
            delta = calc["parts"] - control["parts"]
            c = calc["c"] - control["c"]
            ell = np.arange(c.shape[-1])
            result = info[name] = costs([log["factored"][k] for k in keys], skip)
            result.update(
                max_abs_Dl_uK2=np.max(
                    np.abs(c * ell * (ell + 1) / (2 * np.pi)), axis=(0, 2)
                ).tolist(),
                max_abs_C=np.max(np.abs(c), axis=(0, 2)).tolist(),
                max_abs_components=np.max(abs(delta), axis=0).tolist(),
                max_abs_loglike=float(np.max(abs(delta[:, :3].sum(-1)))),
                changed_simall=int(np.sum(abs(delta[:, 2]) > 1.0e-9)),
                ratio={
                    key: info["mixed"]["timings"][key]["mean_s"] / result["timings"][key]["mean_s"]
                    for key in ("projection", "total")
                },
            )
            if dual:
                result["smooth"] = forces(control["grad"], calc["grad"], scales, scatter)
                result["guided"] = forces(
                    control["grad"] + control["secant"],
                    calc["grad"] + calc["secant"],
                    scales,
                    scatter,
                )

                def load_col(tag):
                    with (
                        np.load(d / f"columns_{tag}_0.npz") as f,
                        np.load(d / f"columns_{tag}_4.npz") as g,
                    ):
                        return np.concatenate((f["jac"], g["jac"]), axis=1)

                ref = load_col("mixed")
                dcol = load_col(name) - ref
                result["jacobian_relative_rms"] = float(np.linalg.norm(dcol) / np.linalg.norm(ref))
                result["jacobian_max_abs"] = float(np.max(abs(dcol)))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--modes", nargs="+", choices=("double", "single"), default=["double", "single"])
    opts = p.parse_args()
    result = {name: evaluate(opts.root, name) for name in opts.modes}
    opts.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for key, run in result.items():
        for kind in ("value", "dual"):
            for method, row in run[kind].items():
                print(
                    key,
                    kind,
                    method,
                    *[round(row["timings"][k]["mean_s"], 4) for k in ("projection", "total")],
                    row.get("max_abs_loglike", 0.0),
                )
