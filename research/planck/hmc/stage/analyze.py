"""Compare measured Planck HMC variants at the same ten physical inputs."""
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "grid"))
from measure import collect, differences, metadata, timings  # noqa: E402


VARIANTS = ("baseline", "joint", "cyclic", "nested", "shift")


def telemetry(root):
    path = root / "gpu_samples.csv"
    if not path.is_file():
        return []
    with path.open() as f:
        return [
            (datetime.strptime(row[0], "%Y/%m/%d %H:%M:%S.%f")
             .replace(tzinfo=timezone.utc).timestamp(), int(row[1].split()[0]))
            for row in list(csv.reader(f))[1:]
        ]


def compare(new, ref, scale):
    raw = differences(new, ref, scale)
    dlog = np.array(raw["planck_delta"])
    delta = new["force"] - ref["force"]
    # Diagnose TE separately because the selected low-ell likelihoods
    # use TT and EE only. The high-ell slice includes the full theory tail.
    te = ref["jac"][:, :, 3, :]
    residual = new["jac"][:, :, 3, :] - te
    te_high = (np.linalg.norm(residual[:, :, 30:], axis=-1)
               / np.linalg.norm(te[:, :, 30:], axis=-1))
    cold = residual[1]
    energy = np.sum(cold**2, axis=-1)
    fraction = np.divide(np.sum(cold[:, :30]**2, axis=-1), energy,
                         out=np.zeros_like(energy), where=energy > 0)
    return dict(
        delta_log_likelihood=dlog.tolist(),
        max_abs_log_likelihood=raw["max_abs_planck"],
        rms_log_likelihood=float(np.sqrt(np.mean(dlog**2))),
        mean_log_likelihood_difference=float(dlog.mean()),
        std_log_likelihood_difference=float(dlog.std()),
        range_log_likelihood=raw["planck_range"],
        max_component_difference=raw["max_abs_component"],
        max_abs_te=raw["max_abs_te_uK2"],
        max_rel_jacobian=raw["max_rel_l2_jacobian"],
        max_rel_jacobian_by_spectrum=np.max(raw["rel_l2_jacobian"], axis=0).tolist(),
        max_rel_jacobian_by_parameter=np.max(raw["rel_l2_jacobian"], axis=1).tolist(),
        max_rel_te_jacobian_from_30=float(te_high.max()),
        min_fraction_low_ell_omega_c_te_squared=float(fraction.min()) if np.all(energy) else None,
        max_rel_force=raw["max_rel_cosmo_force"],
        rms_scaled_force=float(np.sqrt(np.mean((delta[:, :6] * scale[:6])**2))),
        unchanged={k: bool(np.array_equal(new[k], ref[k])) for k in new},
    )


def analyze(root, archive, labels):
    if not labels or labels[0] != "baseline":
        raise ValueError("Start with the baseline")
    witness = metadata(archive / "control")
    points = metadata(root / "points")
    samples = telemetry(root)
    scale = np.asarray(witness["scale"])
    batch = {}
    for name in ("dense", "sparse"):
        cfg = metadata(archive / name)
        batch[name] = collect(archive, name, cfg, witness)
    assert len(points["moves"]) == len(witness["moves"]) == 2
    results = {}
    for name in labels:
        cfg = metadata(root / name)
        for field in ("device", "jax", "blackjax", "names", "scale", "center", "L", "dt", "seed"):
            assert cfg[field] == witness[field], field
        assert cfg["indexed_saves"] and cfg["row_major"] and cfg["chains"] == 2
        assert cfg["grid"] == "sparse" and cfg["transfer_modes"] == 2496
        assert cfg["modes"] == (234 if name == "nested" else 200)
        assert cfg["implicit_jvp"] == (name if name in ("joint", "cyclic") else True)
        expected = f"hmc/stage/{name}.json" if name in ("nested", "shift") else None
        assert cfg["node_design"] == expected
        assert len(cfg["moves"]) == 1 and cfg["moves"][0]["label"] == "hmc"
        data = collect(root, name, cfg, points)
        stats = timings(cfg, "matched", samples)
        assert len(stats["batch_seconds"]) == 4
        assert not stats["hmc_recompile_s"]
        batch[name] = data
        entry = dict(
            timings=stats,
            proposal_probabilities=cfg["moves"][0]["prob"],
            accepted=cfg["moves"][0]["accept"],
            against_dense=compare(data, batch["dense"], scale),
            against_baseline=compare(data, batch["baseline"], scale),
        )
        if name == "baseline":
            entry["against_prior_run"] = compare(data, batch["sparse"], scale)
        results[name] = entry
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("previous", type=Path, help="Previous grid archive's out directory")
    p.add_argument("--variants", nargs="+", default=VARIANTS, choices=VARIANTS)
    p.add_argument("--output", type=Path, default=Path("measurements.json"))
    args = p.parse_args()
    result = analyze(args.root, args.previous, args.variants)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for name, r in result.items():
        costs = r["timings"]
        acc = r["against_dense"]
        print(name, "perturbations, gradient, HMC, peak MiB, max log L, RMS force, max relative force",
              *[round(x, 6) for x in (costs["stage_means"]["pe"], costs["batch_mean"],
                costs["hmc_round_s"][0], costs["sampled_gpu_MiB"] or 0,
                acc["max_abs_log_likelihood"], acc["rms_scaled_force"], acc["max_rel_force"])])


if __name__ == "__main__":
    main()
