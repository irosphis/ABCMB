"""Reduce paired ABCMB replays to portable statistics. No JAX or Planck install needed."""

import argparse
from pathlib import Path
import json
import re

import numpy as np

from .residual_record import PARAMETERS, crosscheck, read


def contrast(c):
    """Posterior displacement estimated on a paired sample, never called a new chain."""
    result = {k: v for k, v in c.items() if k != "parameters"}
    params = c["parameters"]
    if len(params) != 27:
        raise ValueError("Missing nuisance or physical shift estimate")
    result["shifts"] = {
        name: {k: params[name][k] for k in ("shift_in_sd", "mcse_in_sd")} for name in PARAMETERS
    }
    return result


def ratio(x, y):
    return dict(
        median=float(np.median(x / y)),
        p10=float(np.quantile(x / y, 0.10)),
        p90=float(np.quantile(x / y, 0.90)),
        wins=int(np.sum(y < x)),
        count=len(x),
    )


def summarize(folder, disco):
    """Read a local run or the extracted numeric archive."""
    results = folder / "results" if (folder / "results").is_dir() else folder
    cuda = folder / "cuda" if (folder / "cuda").is_dir() else folder
    run = cuda / "runtime" if (cuda / "runtime").is_dir() else cuda / "run"
    revision = (run / "commit.txt").read_text().strip()
    log = read(cuda / "out/regimes/summary.json")
    report = read(results / "comparison.json")
    tags = list(report["costs"])
    common = log["common"]
    methods = (
        common.get("compact_methods")
        or common.get("ray_methods")
        or common.get("controller_methods")
    )
    if (
        tags != methods
        or len(tags) != 4
        or log["lens_reconstruction"]
        or not re.fullmatch("[0-9a-f]{40}", revision)
        or log["batch"] != 16
        or log["completed"] != 72
        or report["positions"] != 1152
        or any(
            log[k] != report[k]
            for k in ("device", "jax", "input_sha256", "stream_sha256", "endpoint_thermal")
        )
        or any(
            disco[k] != report[k]
            for k in ("device", "jax", "input_sha256", "stream_sha256", "positions", "rounds")
        )
        or common != report["table"]
    ):
        raise ValueError("Physical inputs or measurement plan changed")
    checks = crosscheck(read(results / "cobaya.json"), 72, 16, tags)
    clocks = log["calls"]
    baseline = disco["costs"]["disco"]
    stats = {}
    elapsed = {}
    for name in tags:
        data = [clocks[str(i)][name] for i in range(72)]
        cost = report["costs"][name]
        ode, projection = np.array(
            [[d[k] for d in data[12:]] for k in ("ode_s", "project_score_s")]
        )
        total = ode + projection
        if (
            cost["warm_calls"] != 60
            or cost["trials"] != sum(d["trials"] for d in data)
            or cost["rejected"] != sum(d["rejected"] for d in data)
        ):
            raise ValueError("Incomplete ODE accounting")
        np.testing.assert_allclose(
            [ode.mean(), projection.mean(), total.mean()],
            [cost[k] for k in ("ode_s", "projection_with_score_s", "total_s")],
            rtol=1e-12,
            atol=0,
        )
        if "controller_methods" not in common and any(
            d["status_sha256"] != clocks[str(i)][tags[0]]["status_sha256"]
            for i, d in enumerate(data)
        ):
            raise ValueError("Unpaired physical histories")
        elapsed[name] = (ode, projection, total)
        off = report["comparisons"][name + "_to_tight"]
        stats[name] = dict(
            **cost,
            vs_class=contrast(off),
            spectrum_to_class=report["spectra"][name + "_to_tight"],
            relative_to_disco={
                key: cost[key] / baseline[key]
                for key in ("ode_s", "projection_with_score_s", "total_s")
            },
            phase_trials=np.sum([d["phase_trials"] for d in data], axis=0).tolist(),
            phase_rejected=np.sum([d["phase_rejected"] for d in data], axis=0).tolist(),
        )
    matched = {}
    for i, src in enumerate(tags):
        for dest in tags[i + 1 :]:
            key = src + "_to_" + dest
            matched[key] = dict(
                timing={
                    k: ratio(x, y)
                    for k, x, y in zip(
                        ("ode", "projection", "sum"), elapsed[src], elapsed[dest], strict=True
                    )
                },
                score=contrast(report["comparisons"][key]),
                spectra=report["spectra"][key],
            )
    return dict(
        code=revision,
        methods=stats,
        paired=matched,
        components=checks,
        peak_MiB=report["peak_MiB"],
        peak_jax_bytes=max(x["peak_bytes"] for x in clocks.values()),
        model_s=log["model_s"],
        thermal_setup_s=log["prepare_s"],
        grid_s=log["grid_s"],
        median_cpu_s=float(np.median([x["host_s"] for x in log["queue"]["records"][12:]])),
        wall_s=report["wall_s"],
        controller=common.get("controller"),
        mode_budget=common.get("mode_budget"),
        lens=common["compact_lensing"],
        table_bytes=common["table_bytes"],
        band_bytes=common.get("band_layout", {}).get("table_bytes"),
        thermal=report["endpoint_thermal"],
        reference_sha256=log["reference_sha256"],
    )


def record(folders):
    disco = read(Path(__file__).with_name("accuracy-t4.json"))
    runs = [summarize(p, disco) for p in folders]
    return dict(
        **{
            k: disco[k]
            for k in (
                "device",
                "jax",
                "positions",
                "stream_sha256",
                "input_sha256",
                "batch",
                "rounds",
            )
        },
        reference=dict(
            code=disco["revision"],
            cost=disco["costs"]["disco"],
            settings=disco["conditional_disco"],
            vs_class=contrast(disco["comparisons"]["disco_to_tight"]),
        ),
        runs=runs,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("folders", type=Path, nargs="+")
    a = p.parse_args()
    a.out.write_text(json.dumps(record(a.folders), indent=2, allow_nan=False) + "\n")
