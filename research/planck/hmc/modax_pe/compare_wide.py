"""Compare timings and raw score arrays for simultaneous mode batches."""

import argparse
import json
from pathlib import Path

import numpy as np
from reference.cost import telemetry

from .compare import spectra


def load(folder, tag, n):
    parts = []
    for i in range(0, n, 4):
        with np.load(folder / f"{tag}_{i:02d}.npz", allow_pickle=False) as f:
            parts.append(dict(f))
    return {k: np.concatenate([p[k] for p in parts], 1 if k == "jac" else 0) for k in parts[0]}


def read(folder, samples):
    metadata = json.loads((folder / "summary.json").read_text())
    out = {}
    arrays = {}
    for tag, d in metadata["calls"].items():
        n = int(tag.split("_")[1])
        x = arrays[tag] = load(folder, tag, n)
        if (
            x["rows"].shape != (n, 27)
            or x["c"].shape != (n, 4, 2509)
            or x["parts"].shape != (n, 4)
            or x["stats"].shape != (n, 200, 4)
        ):
            raise ValueError("Unexpected score layout")
        if tag.startswith("dual_") and (
            x["jac"].shape != (6, n, 4, 2509) or x["grad"].shape != (n, 27)
        ):
            raise ValueError("Missing physical Jacobian or joint score gradient")
        if (
            not all(np.all(np.isfinite(v)) for v in x.values())
            or np.any(x["stats"][..., 0])
            or np.any(x["stats"][..., 3] != 500)
        ):
            raise ValueError("Invalid physical outputs")
        board = samples[(samples[:, 0] >= d["start"]) & (samples[:, 0] <= d["end"]), 1]
        if not len(board):
            raise ValueError("Missing GPU samples")
        out[tag] = dict(
            first=d["first"],
            layout=d["layout"],
            synchronized_median_s=d["median"],
            warm_calls=len(d["warm"]),
            board_peak_MiB=float(board.max()),
            per_s={k: n / d["median"][k] for k in ("total_s", "evolution_s")},
        )
    expected = {"value_8", "value_16", "value_32", "dual_8", "dual_16"}
    return dict(
        complete="end" in metadata and set(arrays) == expected,
        missing=sorted(expected - set(arrays)),
        metadata={k: v for k, v in metadata.items() if k != "calls"},
        timings=out,
        options={k: v["options"] for k, v in metadata["calls"].items()},
    ), arrays


def contrast(a, b, scale):
    """Compare only rows that exist in both blocks, in their recorded order."""
    n = min(len(a["rows"]), len(b["rows"]))
    np.testing.assert_array_equal(a["rows"][:n], b["rows"][:n])
    ll = b["parts"][:n] - a["parts"][:n]
    np.testing.assert_allclose(ll[:, 3], 0, atol=1.0e-10, rtol=0)
    sky = spectra(a["c"][:n], b["c"][:n])
    result = dict(
        common=n,
        max_abs_Dl_uK2=np.max(sky["max_abs_Dl"], axis=0).tolist(),
        delta_loglike=ll[:, :3].sum(-1).tolist(),
        changed_lowE=int((abs(ll[:, 2]) > 1.0e-9).sum()),
        different_mode_counters=int(np.any(a["stats"][:n] != b["stats"][:n], axis=-1).sum()),
    )
    if "jac" in a and "jac" in b:
        ref = a["grad"][:n] * scale
        diff = (b["grad"][:n] - a["grad"][:n]) * scale
        den = np.linalg.norm(ref[:, :6], axis=-1)
        result.update(
            rel_norm_physical_force=(np.linalg.norm(diff[:, :6], axis=-1) / den).tolist(),
            max_abs_scaled_nuisance=float(np.abs(diff[:, 6:]).max()),
            max_abs_sky_jacobian=float(np.max(np.abs(b["jac"][:, :n] - a["jac"][:, :n]))),
        )
    return result


def measure(root, prefix="wide"):
    data = {}
    record = {}
    gpu = telemetry(root / "gpu_samples.csv")
    for name in ("widecuda", "widemodax"):
        folder = root / (prefix + name[4:])
        record[name], data[name] = read(folder, gpu)
        if record[name]["metadata"]["name"] != name[4:]:
            raise ValueError(f"Unexpected backend in {folder}")
    a, b = (v["metadata"] for v in record.values())
    for k in (
        "device",
        "projection",
        "parameters",
        "scales",
        "rows_sha256",
        "wave_sha256",
        "rounds",
        "producer_batch",
        "projection_batch",
        "allocator",
    ):
        if a[k] != b[k]:
            raise ValueError("Mismatched " + k)
    scale = np.asarray(a["scales"])
    changes = {}
    for name, x in data.items():
        for tag, values in x.items():
            base = tag.split("_")[0] + "_8"
            if tag != base and base in x:
                changes[f"{name}_{base}_to_{tag}"] = contrast(x[base], values, scale)
            other = tag.replace("dual_", "value_")
            if other != tag and other in x:
                changes[f"{name}_{other}_to_{tag}"] = contrast(x[other], values, scale)
    for tag, u in data["widecuda"].items():
        if tag in data["widemodax"]:
            changes[f"cuda_to_modax_{tag}"] = contrast(u, data["widemodax"][tag], scale)
    return dict(
        folders=prefix, measurements=record, changes=changes, spectra=["TT", "EE", "BB", "TE"]
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--prefix", choices=("wide", "pooled"), default="wide")
    args = parser.parse_args()
    report = measure(args.root, args.prefix)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for method, record in report["measurements"].items():
        print(method, record["complete"], record["missing"])
        for label, call in record["timings"].items():
            print(label, call["per_s"], call["board_peak_MiB"])
