"""Match a sampler to its own interval in a potentially multi-process GPU trace."""

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np


def telemetry(path):
    values = []
    with path.open() as f:
        for row in list(csv.reader(f))[1:]:
            if len(row) != 5:
                raise ValueError("Expected time, memory, busy fraction and two clock columns")
            stamp = datetime.strptime(row[0], "%Y/%m/%d %H:%M:%S.%f")
            values.append([stamp.replace(tzinfo=timezone.utc).timestamp(),
                           *[int(t.split()[0]) for t in row[1:]]])
    a = np.asarray(values)
    if not a.size or np.min(np.diff(a[:, 0])) <= 0:
        raise ValueError("Telemetry timestamps are missing or out of order")
    return a


def report(path, sample, diagnostics, pilot):
    run = diagnostics["run"]
    cfg = sample["config"]
    if len(sample["sessions"]) != 1 or run["source"] not in ("ABCMB", "ABCMB-modax"):
        raise ValueError("Expected a single uninterrupted ABCMB launch")
    session = sample["sessions"][0]
    if session["starting_round"] != 0 or int(sample["completed"]) != run["samples_per_chain"]:
        raise ValueError("Incomplete or mismatched sample")
    if bool(session.get("reused_anchor")) != bool(pilot):
        raise ValueError("Supply the pilot summary exactly when the expansion was reused")
    anchor = 0.
    if pilot:
        if pilot["anchor_sha256"] != sample["anchor_sha256"]:
            raise ValueError("The supplied pilot has different proposal coefficients")
        anchor = sum(row["anchor_s"] for row in pilot["sessions"] if "anchor_s" in row)
        if not anchor:
            raise ValueError("No timing record for building the anchor")
    t = telemetry(path)
    elapsed = session["wall_s"]
    init = session["initialization_s"]
    # Earlier runs recorded unix_start *after* the likelihood was loaded.
    # wall_s begins before setup. Use the matching end and duration so that
    # a preceding benchmark cannot supply this run's memory high-water mark.
    finish = session["unix_end"]
    start = finish - elapsed
    t = t[(t[:, 0] >= start) & (t[:, 0] <= finish)]
    if len(t) < 2:
        raise ValueError("Need at least two samples during this session")
    warm = t[t[:, 0] >= start + init + sum(run["first_rounds_s"])]
    if not len(warm):
        raise ValueError("No steady-state telemetry overlaps the sampling process")
    quantiles = [5., 50., 95.]
    total = elapsed+anchor
    return dict(
        sampler=cfg["solver"], target=cfg["target"], device=run["device"],
        proposals=run["transitions"], rounds=run["samples_per_chain"],
        chains=run["chains"], session_s=elapsed, initialization_s=init,
        setup_s=session["setup_s"], binding_s=session.get("binding_s", {}),
        first_solve_stages_s=session.get("forward_first_s"), first_rounds_s=run["first_rounds_s"],
        reused_anchor_construction_s=anchor, session_plus_anchor_s=total,
        seconds_per_warm_round=run["mean_warm_round_s"],
        seconds_per_stage=run["warm_stage_s"],
        proposals_per_warm_s=run["warm_proposals_per_s"],
        proposals_per_session_s=run["transitions"]/elapsed,
        peak_JAX_MiB=run["peak_MiB"], peak_board_sample_MiB=float(t[:, 1].max()),
        telemetry_n=len(t), warm_n=len(warm), max_gap_s=float(max(np.diff(t[:, 0]))),
        percentiles=quantiles, warm_busy_pct=np.percentile(warm[:, 2], quantiles).tolist(),
        warm_sm_clock_MHz=np.percentile(warm[:, 3], quantiles).tolist(),
        warm_memory_clock_MHz=np.percentile(warm[:, 4], quantiles).tolist(),
        per_parameter={key: dict(bulk_per_session_s=val["ess_bulk"]/elapsed,
                                 tail_per_session_s=val["ess_tail"]/elapsed,
                                 bulk_per_session_plus_anchor_s=val["ess_bulk"]/total,
                                 tail_per_session_plus_anchor_s=val["ess_tail"]/total)
                       for key, val in diagnostics["parameters"].items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("diagnostics", type=Path)
    parser.add_argument("telemetry", type=Path)
    parser.add_argument("--pilot-summary", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    settings = [json.loads(p.read_text()) if p is not None else None for p in
                (args.summary, args.diagnostics, args.pilot_summary)]
    data = report(args.telemetry, *settings)
    args.out.write_text(json.dumps(data, allow_nan=False, indent=2)+"\n")
    print(data["session_s"], data["proposals_per_warm_s"], data["peak_board_sample_MiB"])
