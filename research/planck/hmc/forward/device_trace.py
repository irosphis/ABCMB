"""Aggregate device events without summing overlapping intervals into busy time."""

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path

import ijson


def events(path):
    with gzip.open(path, "rb") as stream:
        yield from ijson.items(stream, "traceEvents.item", use_float=True)


def reduce_trace(folder):
    path = next(folder.rglob("*.trace.json.gz"))
    pids = set()
    for event in events(path):
        if event.get("name") == "process_name":
            name = event.get("args", {}).get("name", "").lower()
            if "gpu" in name and "counter" not in name:
                pids.add(event["pid"])
    assert pids
    spans = []
    groups = defaultdict(lambda: [0, 0.])
    for event in events(path):
        if event.get("pid") not in pids or event.get("ph") != "X" or "dur" not in event:
            continue
        t = event["ts"] / 1e6
        dt = event["dur"] / 1e6
        spans.append((t, t + dt))
        name = event["name"][:130]
        groups[name][0] += 1
        groups[name][1] += dt
    spans.sort()
    start = stop = spans[0][0]
    busy = 0.
    for a, b in spans:
        busy += max(0., b - max(a, stop))
        stop = max(b, stop)
    top = sorted(groups.items(), key=lambda item: -item[1][1])
    return dict(count=len(spans), busy_s=busy, span_s=stop-start,
                total_device_s=sum(t for n, t in groups.values()),
                under_5us=sum(b-a < 5e-6 for a, b in spans),
                top=[dict(name=k, count=n, seconds=t) for k, (n, t) in top[:60]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = reduce_trace(args.profile)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print({k: v for k, v in result.items() if k != "top"})
