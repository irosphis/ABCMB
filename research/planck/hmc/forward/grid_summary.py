"""Summarize the two integrator families without uploading all projected spectra."""

import argparse
import json
from pathlib import Path

import numpy as np


def summary(report):
    rows = report["deltas"]
    out = {k: v for k, v in report.items() if k != "deltas"}
    out["max_plik_closure"] = max(v["max_plik_closure"] for v in rows.values())
    ref = "rodas5p_x4"
    out["grid_reference"] = ref
    out["comparison"] = {}

    def components(row):
        return row["delta_loglike"], row["TT_1000_1499"]["delta_plik"]

    def diagnostics(a, b):
        row = rows[f"{a}_to_{b}"]
        total, band = components(row)
        result = {
            "centered_rms": float(np.std(total)),
            "max_abs": float(np.max(np.abs(total))),
            "TT_1000_1499_plik_centered_rms": float(np.std(band)),
            "TT_1000_1499_plik_max_abs": float(np.max(np.abs(band))),
            "TT_1000_1499_peak_Dl": max(row["TT_1000_1499"]["peak_abs_Dl"]),
        }
        if b != "CLASS":
            joint = rows[f"{a}_dual_to_{b}_dual"]
            result.update(
                scaled_force_rms=joint["force_rms"][:6],
                scaled_force_max_abs=joint["max_abs_force"][:6],
            )
        return result

    for key in out["methods"]:
        line = {"to_CLASS": diagnostics(key, "CLASS")}
        if key != ref:
            first = components(rows[f"{key}_to_{ref}"])
            second = components(rows[f"{ref}_to_CLASS"])
            observed = components(rows[f"{key}_to_CLASS"])
            line["to_reference"] = diagnostics(key, ref)
            # The total log likelihood is exactly additive. The TT contribution
            # can depend on the path through the correlated covariance.
            np.testing.assert_allclose(
                np.add(first[0], second[0]), observed[0], atol=1.0e-10, rtol=0.0
            )
            line["correlation_with_residual_to_CLASS"] = float(
                np.corrcoef(first[0], second[0])[0, 1]
            )
        out["comparison"][key] = line
    out["phase_ceiling"] = diagnostics("combined_local", "combined_phase")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    table = summary(json.loads(args.report.read_text()))
    args.output.write_text(json.dumps(table, indent=2, allow_nan=False) + "\n")
