"""Generate two reproducible grid experiments from the pinned upstream design."""
import json
from pathlib import Path

from abcmb.utils.knodes import DESIGNS, KSets


def designs():
    source = DESIGNS["lcdm_act_2026_12"]
    base = [s.n for s in source.ksets]
    if base != [45, 40, 40, 35, 29, 27]:
        raise ValueError("Expected the pinned six-interval ACT design")
    for name, counts in (("shift", [41, 36, 40, 43, 29, 27]),
                         ("nested", [45, 40, 40, 69, 29, 27])):
        rows = [[s.k_lo, s.k_hi, n, s.coord] for s, n in zip(source.ksets, counts)]
        KSets(rows)
        yield name, {"ksets": rows}


if __name__ == "__main__":
    for name, values in designs():
        Path(__file__).with_name(name + ".json").write_text(json.dumps(values, indent=2) + "\n")
