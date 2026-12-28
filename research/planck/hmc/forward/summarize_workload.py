"""Summarize synchronized cold and warm costs and compare direct numerical targets."""

import argparse
import json
from pathlib import Path

import numpy as np

from common import fixture


def summarize(source, control=None):
    raw = json.loads((source/"summary.json").read_text())
    report = {k: v for k, v in raw.items() if k != "passes"}
    scale = np.asarray(raw["scale"])
    x = fixture().reshape(-1, len(scale))
    ell = np.arange(2509)
    weight = ell*(ell+1)/(2.*np.pi)
    fields = ["seconds", "background_s", "evolution_s", "projection_s", "scoring_s"]
    if control:
        ref = []
        for j, params in enumerate(x):
            with np.load(control/f"point_{j}.npz") as d:
                np.testing.assert_allclose(params, d["x"], rtol=0., atol=1.e-12)
                ref.append(np.sum(d["parts"][:3]))
        ref = np.array(ref)

    for label, widths in raw["passes"].items():
        group = report[label] = {}
        for width, batches in widths.items():
            n = int(width)
            methods = group[width] = {}
            if len(batches) < 2 or not all(b["index"] == i for i, b in enumerate(batches)):
                raise ValueError("Expected one cold and at least one warm batch in order")
            indices = np.arange(n*len(batches)) % len(x)
            for key in batches[0]["methods"]:
                runs = [b["methods"][key] for b in batches]
                medians = {f: np.median([r[f] for r in runs[1:]]) for f in fields}
                rows = methods[key] = dict(first_s=runs[0]["seconds"], medians=medians,
                                           evaluations_per_s=n/medians["seconds"],
                                           warm_range_s=[f(r["seconds"] for r in runs[1:])
                                                         for f in (min, max)])
                values, reference = [], []
                for i in range(len(batches)):
                    for name, col in ((key, values), ("native", reference)):
                        with np.load(source/f"{name}_{label}_{n}_{i}.npz") as data:
                            sample = dict(data)
                        np.testing.assert_array_equal(sample["x"], x[indices[i*n:i*n+n]])
                        col.append(sample)

                def join(items, field):
                    result = np.concatenate([a[field] for a in items])
                    if not np.isfinite(result).all():
                        raise ValueError("Nonfinite "+field)
                    return result

                p = join(values, "parts")
                dp = p-join(reference, "parts")
                np.testing.assert_allclose(dp[:, 3], 0., atol=1.e-10)
                dc = join(values, "c")-join(reference, "c")
                rows.update(max_abs_Dl=np.max(abs(dc*weight), axis=(0, 2)).tolist(),
                            delta_loglike=dp[:, :3].sum(-1).tolist(),
                            max_parts=np.max(abs(dp[:, :3]), axis=0).tolist(),
                            lowE_changes=int(np.sum(abs(dp[:, 2])>1.e-9)))
                if control:
                    d = p[:, :3].sum(-1)-ref[indices]
                    rows.update(class_centered_rms=float(d.std()), class_offset=float(d.mean()))
                if label == "dual":
                    a, b = join(values, "grad"), join(reference, "grad")
                    diff = np.abs((a-b)*scale)
                    rows.update(max_scaled_gradient=np.max(diff, axis=0).tolist(),
                                rms_scaled_gradient=np.sqrt(np.mean(diff**2, axis=0)).tolist())
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("--control", type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    result = summarize(args.source, args.control)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
