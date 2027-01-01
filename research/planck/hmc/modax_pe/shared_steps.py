"""A single pre-observation step rule shared by all live sensitivity copies.

Only the early block has the new static tag. Later calls reuse the original
kernel with the start time as the window marker on every copy.
"""

import argparse
from pathlib import Path

from . import growth_guard

MARKER = "\nABCMB_SHARED_STEPS = True\n"


def transform(code, *, undo=False):
    from .step_limit import PROBE, ceiling

    if undo:
        if not code.endswith(MARKER):
            raise ValueError("Missing shared response marker")
        code = code[: -len(MARKER)]
    old = ceiling(growth_guard.BASE, "probe")
    joint = old.replace("if PREFIX:", "if PREFIX and not SHARED:") + growth_guard.cap_code("SHARED")
    switch = PROBE + '    SHARED = bool(getattr(plan.system.hook,"_abcmb_shared",False))\n'
    for pair in ((PROBE, switch), (old, joint)):
        left, right = pair[::-1] if undo else pair
        if code.count(left) != 1:
            raise ValueError("Unexpected probe loop")
        code = code.replace(left, right)
    return code if undo else code + MARKER


def overlay(dest):
    from .step_limit import build

    build(
        dest,
        growth_guard.BASE,
        selected_saves=True,
        probe_window=True,
        probe_directed=True,
        stage_storage=True,
    )
    path = dest / "modax" / "_generated.py"
    original = path.read_text()
    result = transform(original)
    if transform(result, undo=True) != original:
        raise ValueError("Failed source round trip")
    compile(result, str(path), "exec")
    path.write_text(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("destination", type=Path)
    overlay(p.parse_args().destination)
