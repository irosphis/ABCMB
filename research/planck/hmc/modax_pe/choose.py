"""Select a thread layout solely by the synchronized two-row joint benchmark."""

import argparse
import json
from pathlib import Path


def choose(directory, names):
    controls = []
    for name in names:
        run = directory / name
        if not (run / "dual.npz").is_file() or not (run / "summary.json").is_file():
            continue
        report = json.loads((run / "summary.json").read_text())
        options = report["options"]
        if (
            report["kernel"]["max_step"] != 0.03
            or not options["compact"]
            or options["drop_frozen"]
            or report["precision"] != "double"
        ):
            raise ValueError("Only compare otherwise identical matched precision controls")
        dual = report["calls"]["dual"]
        if "end" not in report or dual.get("invalid"):
            continue
        seconds = dual["evolution"]["median_s"]
        width = options["max_directions_per_thread"]
        if seconds > 0.0 and width in (1, 2, 4):
            controls.append((seconds, width))
    if not controls:
        raise RuntimeError("No successful width control")
    return min(controls)[1]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("names", nargs="+")
    a = parser.parse_args()
    print(choose(a.directory, a.names))
