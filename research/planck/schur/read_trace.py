"""Aggregate JAX device activities. Keep overlapping events separate from wall time."""

import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

import ijson


def main():
    path = next(Path("profile").rglob("*.trace.json.gz"))
    print("Compressed trace bytes", path.stat().st_size, flush=True)
    procs = {}
    counts = Counter()
    groups = defaultdict(lambda: [0, 0.0, 0.0])
    examples = []
    raw = defaultdict(list)
    with gzip.open(path, "rb") as f:
        for ev in ijson.items(f, "traceEvents.item", use_float=True):
            name = ev.get("name", "")
            pid = ev.get("pid", 0)
            args = ev.get("args", {})
            if name == "process_name":
                procs[pid] = args.get("name", "")
            if ev.get("ph") != "X" or "dur" not in ev:
                continue
            counts[pid] += 1
            if counts[pid] <= 3:
                examples.append(str(ev)[:1600])
            if "GPU" not in procs.get(pid, "").upper() and pid not in (1, 2, 3):
                continue
            if "counter" in procs.get(pid, "").lower():
                continue
            start = ev["ts"]
            duration = ev["dur"]
            raw[pid].append((start, start + duration))
            kernel = args.get("long_name", name)
            hlo = str(args.get("hlo_op", args.get("hlo_name", "")))
            op = str(args.get("tf_op", ""))
            key = (pid, name[:220], op[-400:], hlo[-90:], kernel[:160])
            row = groups[key]
            row[0] += 1
            row[1] += duration
            row[2] = max(row[2], duration)
    report = dict(
        processes=procs,
        events=counts,
        examples=examples,
        timing={},
        columns=["pid", "name", "op", "hlo", "kernel", "count", "sum_us", "max_us"],
    )
    for pid, rows in raw.items():
        rows.sort()
        t0 = end = rows[0][0]
        busy = 0.0
        for a, b in rows:
            busy += max(0, b - max(end, a))
            end = max(end, b)
        report["timing"][pid] = dict(
            span_us=end - t0, busy_us=busy, sum_us=sum(b - a for a, b in rows)
        )
    print("GPU events", report["timing"], counts.most_common(6), flush=True)
    rows = [list(k) + r for k, r in sorted(groups.items(), key=lambda item: -item[1][1])]
    report["groups"] = len(rows)
    print("Top device kernels", [(r[1][:40], round(r[-2])) for r in rows[:7]], flush=True)
    Path("out/trace.json").write_text(json.dumps(report, indent=2))
    with gzip.open("out/kernels.json.gz", "wt") as f:
        json.dump(rows, f)
    assert rows


if __name__ == "__main__":
    main()
