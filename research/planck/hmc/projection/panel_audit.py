"""Upper envelope for the FP32 residual alone on every usable unit segment."""

import argparse
import json
from pathlib import Path

import numpy as np

from .debye_pair import coefficients
from .panels import PANELS, UNIT


def residual_envelope(table, panel):
    """Overbound representation, rounding of t and an unfused FP32 Horner recurrence.

    The bound is relative to the exact polynomial with stored FP64 coefficients.
    Restrict the magnitude of every coefficient so intermediate overflow is impossible.
    """
    if not panel.compact or panel.grid != UNIT:
        raise ValueError("This bound is for compact unit panels")
    if table.dtype != np.float64 or table.shape != (len(table), UNIT.knots, 2):
        raise ValueError("Require a complete binary64 coefficient array")
    y = table.reshape(len(table), UNIT.segments, UNIT.degree + 1, 2)
    tail = np.abs(y[:, :, panel.leading :])
    if not np.isfinite(tail).all() or tail.max() > 1:
        raise ValueError("Residual coefficients must be finite and at most one in magnitude")
    # An input coefficient for t^i is rounded, sees at most i + 1 additions,
    # i multiplications, and i uses of the same rounded coordinate. The
    # product bound does not require independent rounding errors.
    degree = np.arange(tail.shape[2])
    count = 3 * degree + 2
    nu = count * (np.finfo(np.float32).eps / 2)
    gamma = nu / (1.0 - nu)
    # Include an additive term for gradual underflow in the short recurrence.
    error = np.sum(tail * gamma[None, None, :, None], axis=2)
    error += 128 * float(np.finfo(np.float32).tiny)
    # Round the computed envelope slightly outwards to cover the FP64 reduction.
    error *= 1 + 128 * np.finfo(float).eps
    x_right = (1.0 + np.arange(UNIT.segments)) * UNIT.width
    return {
        "max_abs": float(error.max()),
        "max_x_scaled": float((error * x_right[None, :, None]).max()),
        "segments": int(error.size),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("specs", type=Path, help="NPZ with the [nl, 8] ABCMB spec array")
    p.add_argument("output", type=Path)
    args = p.parse_args()
    with np.load(args.specs, allow_pickle=False) as z:
        table = coefficients(z["spec"], UNIT)
    report = {k: residual_envelope(table, v) for k, v in PANELS.items() if v.compact}
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
