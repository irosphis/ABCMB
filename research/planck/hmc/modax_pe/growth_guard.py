"""Cap pre-observation steps by growth and free-streaming time scales.

The guard changes only the upper bound on a step, never the embedded
acceptance test, the initial conditions or the physical event locations.
"""

import argparse
import math
from pathlib import Path

BASE = 0.03
LIMIT = 4 * BASE
PHASE = 0.24
RADIATION = 2.0e-6  # Conservative H_r in inverse Mpc for this LCDM suite.
MARKER = "\nABCMB_GROWTH_GUARD = True\n"


def settings():
    return dict(base=BASE, limit=LIMIT, phase=PHASE, radiation=RADIATION)


def kernel():
    """Verified hash of the marked source overlay, including the five-channel hook."""
    return dict(
        source_sha256="79c9c454666fd040c16a0812cc0736c51491f860a02f5746c2a334a5cefcc6eb",
        max_step=BASE,
        ceiling_scope="growth",
        guard=settings(),
        physical_sources=True,
        saves="selection",
    )


def growth(z):
    """Amplification of the autonomous scalar equation for one modax Rodas5P step."""
    from modax import _rodas5P as R

    stage = []
    u = 1.0
    for s in range(1, 9):
        q = sum(getattr(R, f"C{s}{j}") * v for j, v in enumerate(stage, 1))
        inc = (z * u + q) / (1 / R.GAMMA - z)
        stage.append(inc)
        if s < 6:
            u = 1.0 + sum(getattr(R, f"A{s + 1}{j}") * v for j, v in enumerate(stage, 1))
        else:
            u += inc
    return u


def estimate():
    """Scalar truncation diagnostic only. Coupled spectra need a separate test."""
    return {str(b): abs(math.log(growth(b * LIMIT)) - b * LIMIT) * 14 / LIMIT for b in (2, 3, 4)}


def upper_bound(x, wave, first):
    if wave <= 0 or not all(math.isfinite(v) for v in (x, wave, first)):
        raise ValueError("Require log scale factors and a positive wave number")
    return max(BASE, min(LIMIT, first - x, PHASE * RADIATION * math.exp(-x) / wave))


def cap_code(condition):
    """One guarded trial step for either the value or the joint interval kernel."""
    return f"""            if {condition} and times[1] > t:
                light = {PHASE * RADIATION!r} * math.exp(-t) / p_local[0]
                # Numba CUDA MLIR 0.5.2 lowers binary minima only.
                ceiling = max({BASE}, min({LIMIT}, min(times[1] - t, light)))
                dt_use = min(dt, ceiling)
"""


def transform(code, *, undo=False):
    from .step_limit import HIERARCHY, PROBE_AT, ceiling

    if undo:
        if not code.endswith(MARKER):
            raise ValueError("Missing growth guard marker")
        code = code[: -len(MARKER)]
    old = ceiling(BASE)
    guarded = old + cap_code("PREFIX and EARLY")
    for a, b in ((PROBE_AT, HIERARCHY), (old, guarded)):
        before, after = (b, a) if undo else (a, b)
        if code.count(before) != 1:
            raise ValueError("Unexpected modax interval loop")
        code = code.replace(before, after)
    return code if undo else code + MARKER


def overlay(destination):
    from .source_store import overlay as observer

    observer(destination)
    path = destination / "modax" / "_generated.py"
    original = path.read_text()
    code = transform(original)
    if transform(code, undo=True) != original:
        raise ValueError("Growth guard must be reversible")
    compile(code, str(path), "exec")
    path.write_text(code)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("destination", type=Path)
    overlay(p.parse_args().destination)
