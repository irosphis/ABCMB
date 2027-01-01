"""Audit complete physical response measurements against the archived T4 trajectories."""

import argparse
import json
from pathlib import Path
import re

import numpy as np
from reference.cost import telemetry
from .compare_forces import forces
from .residual_record import SCORES, read
from .band_force import MATCHED, SIZE, N, STEPS, difference, digest, relative, validate


def provenance(root):
    """Read the archived checkout without using the current working tree."""
    for folder in (root / "run", root.parent / "runtime", root.parent / "run"):
        path = folder / "commit.txt"
        if path.exists():
            sha = path.read_text().strip()
            if not re.fullmatch("[0-9a-f]{40}", sha):
                raise ValueError(f"Invalid revision in {path}")
            return sha
    raise ValueError(f"No archived checkout for {root}")


def audit(root):
    path = root.parent
    record = read(
        (path / "results" if (path / "results").is_dir() else path.parent) / "cobaya.json"
    )
    expected = {f"band-force/dual_{i:03d}.npz" for i in range(SIZE)}
    if (
        tuple(record["components"]) != SCORES
        or set(record["files"]) != expected
        or record["count"] != N * SIZE
        or any(r["n"] != N for r in record["files"].values())
    ):
        raise ValueError("Incomplete independent process rescore of column spectra")
    maximum = np.max([r["max_abs"] for r in record["files"].values()], axis=0)
    np.testing.assert_array_equal(maximum, record["max_abs"])
    if maximum.shape != (4,) or not np.all((maximum >= 0) & (maximum < 1.0e-8)):
        raise ValueError("Invalid CPU residuals")
    return dict(count=N * SIZE, max_abs=maximum.tolist())


def inputs(path, mode, *, transpose=False):
    vectors = []
    for i in range(SIZE):
        with np.load(path / f"{mode}_{i:03d}.npz", allow_pickle=False) as f:
            row = {}
            for k in ("c", "parts", "grad", "rows", "recorded"):
                key = "transpose_" + k if transpose and k in ("c", "parts", "grad") else k
                row[k] = f[key]
            if "transpose_c" in f:
                validate(row["c"], row["parts"], row["grad"], f["stats"])
            vectors.append(row)
    d = {k: np.concatenate([p[k] for p in vectors], axis=0) for k in vectors[0]}
    if digest(d["rows"]) != MATCHED or not all(np.isfinite(q).all() for q in d.values()):
        raise ValueError("Expected matching finite posterior positions")
    return d


def compare(a, b, scales):
    np.testing.assert_array_equal(a["rows"], b["rows"])
    np.testing.assert_array_equal(a["recorded"], b["recorded"])
    np.testing.assert_allclose(a["parts"][:, 3], b["parts"][:, 3], rtol=0, atol=1.0e-8)
    ell = np.arange(2509)
    cl = b["c"] - a["c"]
    delta = (b["parts"] - a["parts"])[:, :3]
    score = delta.sum(axis=1)
    x = a["rows"]
    scatter = (x - x.mean(0)) / np.sqrt(len(x) - 1)
    return dict(
        max_abs_Dl_uK2=np.max(abs(cl) * ell * (ell + 1) / (2 * np.pi), axis=(0, 2)).tolist(),
        score_centered_rms=float(np.std(score)),
        score_mean=float(score.mean()),
        score_max_abs=float(np.max(abs(score))),
        score_component_rms=np.std(delta, axis=0).tolist(),
        changed_simall=int(np.count_nonzero(abs(delta[:, 2]) > 1e-10)),
        scaled_rms_by_coordinate=np.sqrt(
            np.mean(((b["grad"] - a["grad"]) * scales) ** 2, axis=0)
        ).tolist(),
        smooth=forces(a["grad"], b["grad"], scales, scatter),
    )


def validate_stencils(root, log, columns, scale):
    actual = columns["grad"][0] * scale
    rows = []
    if len(log["finite_differences"]) != len(STEPS):
        raise ValueError("Missing live difference stencils")
    for i, row in enumerate(log["finite_differences"]):
        with np.load(root / f"differences_{i}.npz", allow_pickle=False) as f:
            t = f["cosmology"]
            u = f["nuisance"]
            np.testing.assert_array_equal(f["row"], columns["rows"][0])
            np.testing.assert_allclose(f["ad"], actual, rtol=1e-12, atol=1e-12)
        if t.shape != (16, 4) or u.shape != (42, 4) or row["step"] != STEPS[i]:
            raise ValueError("Changed finite difference grid")
        fd = difference(t[:12:2], t[1:12:2], row["step"])
        nui = difference(*np.split(u, 2), row["nuisance_step"])
        np.testing.assert_allclose(np.r_[fd, nui], row["fd_scaled"], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(relative(actual[:6], fd), row["cosmology_relative"])
        np.testing.assert_allclose(relative(actual[6:], nui), row["nuisance_relative"])
        np.testing.assert_allclose(actual, row["analytic_scaled"], rtol=1e-12, atol=1e-12)
        if row["changed_simall_pairs"] != np.count_nonzero(t[:12:2, 2] != t[1:12:2, 2]):
            raise ValueError("Changed SimAll stencil")
        np.testing.assert_allclose(np.max(abs(t[12:] - columns["parts"][0])), row["repeat_max_abs"])
        rows.append(row)
    return rows


def report(root, old, reference):
    folder = root / "band-force"
    log = read(folder / "summary.json")
    stored = read(old / "pipelinesingle/summary.json")
    other = read(old / "disco/summary.json")
    shared = log.get("controller") == "shared_response"
    if (
        log["evolution_profile"]["name"] != ("guarded164" if shared else "weighted164")
        or (not shared and log["controller"] != "weighted_response")
        or log["lens_reconstruction"]
        or log["smooth_terms"] != [0, 1, 3]
        or len(log["calls"]) != SIZE
        or log["input_sha256"] != MATCHED
        or log["device"] != "Tesla T4"
        or any(
            v[k] != log[k]
            for v in (other, stored)
            for k in ("device", "jax", "names", "input_sha256", "rounds")
        )
    ):
        raise ValueError("Inconsistent live measurement")
    double = read(reference / "summary.json")
    for case in (stored, other, double):
        for key in (
            "device",
            "jax",
            "batch",
            "names",
            "scales",
            "components",
            "lens_reconstruction",
        ):
            if case[key] != log[key]:
                raise ValueError(f"Unmatched historical {key}")
    scales = np.asarray(log["scales"])
    np.testing.assert_array_equal(scales, stored["scales"])
    fp64 = inputs(reference, "full")
    staged = inputs(old / "pipelinesingle", "dual")
    disco = inputs(old / "disco", "dual")
    columns = inputs(folder, "dual")
    reverse = inputs(folder, "dual", transpose=True)
    stencils = validate_stencils(folder, log, columns, scales)
    data = [log["calls"][str(i)] for i in range(SIZE)]
    for i, row in enumerate(data):
        if row["order"] != ["columns", "transpose"][:: 1 if i % 2 == 0 else -1]:
            raise ValueError("Unbalanced direction schedule")
        if max(abs(np.array(row["ratio"]) - 1)) > log["common"]["schedule"]["margin"]:
            raise ValueError("Out-of-grid record")

    def summary(rows, *keys):
        return {k: float(np.mean([p[k] for p in rows[2:]])) for k in keys}

    def stages(rows):
        mean = summary(rows, "evolution_s", "projection_s", "score_s")
        return dict(
            ode=mean["evolution_s"],
            projection_and_score=mean["projection_s"] + mean["score_s"],
            device_stages=sum(mean.values()),
        )

    first = read(root / "compile_together.json")
    if first["kernel"] != log["kernel"] or first["variant"] != "together":
        raise ValueError("Compiled and runtime perturbation kernels disagree")
    base = stored["calls"]["dual"]["overlap"]["records"]
    costs = {"previous": stages(base), "conditional_disco": stages(other["calls"]["dual"])}
    mean = summary(data, "evolution_s", "columns_s", "transpose_s", "preparation_s")
    for key in ("columns", "transpose"):
        cost = mean[key + "_s"]
        costs[key] = dict(
            ode=mean["evolution_s"],
            projection_and_score=cost,
            device_stages=mean["evolution_s"] + cost,
        )
    trace = telemetry(root / "gpu_samples.csv")
    extra = {}
    if shared:
        from .shared_steps_report import check

        extra["paired_response"] = check(
            root, log, inputs(folder, "original"), columns, fp64, scales
        )
        if (root / "disco/summary.json").is_file():
            from . import same_board

            extra["same_board"] = same_board.check(root, log, extra["paired_response"])
    return dict(
        **extra,
        positions=N * SIZE,
        batch=N,
        scales=scales.tolist(),
        code=dict(
            live=provenance(root), historical=provenance(old), fp64=provenance(reference.parent)
        ),
        rescore=audit(root),
        jax=log["jax"],
        mean_calls=[3, 4, 5, 6],
        input_sha256=MATCHED,
        component_order=log["components"],
        spectrum_order=["TT", "EE", "BB", "TE"],
        names=log["names"],
        evolution_profile=log["evolution_profile"],
        device=log["device"],
        packages=log["packages"],
        stage_images_s=first["elapsed_s"],
        image_cache_hits=[r["cache_hits"] for r in first["images"]],
        cubin_sha256=[r["sha256"] for r in first["images"]],
        first_call=data[0],
        host_setup_s=log["host_setup_s"],
        grid_s=log["grid_s"],
        runtime_seconds=log["end"] - log["start"],
        fd_s=log["differences_s"],
        sampled_peak_MiB=int(trace[:, 1].max()),
        peak_jax_bytes=max(d["peak_bytes"] for d in data),
        optical_bytes=log["optical_bytes"],
        preparation_s=mean["preparation_s"],
        cpu_production_s=summary(log["queue"]["records"], "host_s")["host_s"],
        times_s=costs,
        stencils=stencils,
        differences={
            k: compare(a, b, scales)
            for k, a, b in [
                ("fp64_to_previous", fp64, staged),
                ("fp64_to_conditional_disco", fp64, disco),
                ("fp64_to_columns", fp64, columns),
                ("columns_to_transpose", columns, reverse),
                ("previous_to_columns", staged, columns),
            ]
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "old", "reference", "report"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    data = report(args.out, args.old, args.reference)
    args.report.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print(data["times_s"])
