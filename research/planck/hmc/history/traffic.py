"""Attribute matched GPU trace events to the two full tangent-table transposes."""

import argparse
import gzip
import json
import re
from pathlib import Path


def summarize(path):
    slab = json.loads((path / "slab.json").read_text())
    trace = json.loads((path / "trace.json").read_text())
    device, = trace["timing"]
    timing = trace["timing"][device]
    with gzip.open(path / "kernels.json.gz", "rt") as f:
        kernels = [row for row in json.load(f) if str(row[0]) == device]
    with gzip.open(path / "hlo.txt.gz", "rt") as f:
        hlo = f.readlines()

    # The optimizer flattens the k, cosmology and time axes before each
    # transpose. Match both result shapes and the compiled kernel names.
    rows = slab["k"] * slab["chains"] * slab["saved_times"]
    directions = slab["directions"]
    shapes = {f"{rows},{directions},103", f"{directions},{rows},103"}
    matched = []
    for line in hlo:
        match = re.match(r"\s*(?:ROOT )?%([\w.]+) = f64\[([\d,]+)\].*? fusion\(", line)
        if not match or match[2] not in shapes or "transpose" not in match[1]:
            continue
        name = match[1].replace(".", "_")
        events = [row for row in kernels if row[1] == name]
        if events:
            matched.append(dict(kernel=name, shape=match[2], count=sum(e[5] for e in events),
                                total_s=sum(e[6] for e in events) * 1e-6))
    if len(matched) != 2 or {m["shape"] for m in matched} != shapes:
        raise ValueError("Expected two matching full-table transposes in the baseline trace")
    assert matched[0]["count"] == matched[1]["count"]
    transpose_s = sum(m["total_s"] for m in matched)
    size = directions * rows * 103 * 8
    traffic = 2 * size * sum(m["count"] for m in matched)
    return dict(
        slab=slab,
        gpu_events=trace["events"][device],
        span_s=timing["span_us"] * 1e-6,
        busy_s=timing["busy_us"] * 1e-6,
        summed_event_s=timing["sum_us"] * 1e-6,
        transposes=matched,
        transpose_s=transpose_s,
        fraction_of_summed_events=transpose_s / (timing["sum_us"] * 1e-6),
        table_bytes=size,
        logical_read_write_bytes=traffic,
        implied_GB_per_s=traffic * 1e-9 / transpose_s,
        top_events=[
            dict(name=r[1], count=r[5], total_s=r[6] * 1e-6)
            for r in sorted(kernels, key=lambda row: -row[6])[:12]
        ],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    print(json.dumps(summarize(parser.parse_args().path), indent=2, allow_nan=False))
