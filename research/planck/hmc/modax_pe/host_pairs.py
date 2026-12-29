"""Compare independent CPU dispatch of the same compiled thermal pairs."""

import time

import numpy as np


def compare(native, parallel, positions):
    """Run in both orders, preserving every input column and output layout."""
    calls = {"serial": native, "parallel": parallel}
    rows = []
    for i, x in enumerate(positions):
        values = {}
        timing = {}
        for name in tuple(calls) if i % 2 == 0 else tuple(reversed(calls)):
            before = time.perf_counter()
            values[name] = calls[name](x)
            timing[name] = time.perf_counter() - before
        for a, b in zip(values["serial"], values["parallel"], strict=True):
            if a.shape != b.shape or a.dtype != b.dtype or not np.all(np.isfinite(a)):
                raise ValueError("Invalid background output")
            if not np.array_equal(a, b):
                raise ArithmeticError("Independent workers changed a physical pair")
        rows.append(timing)
    if not rows:
        raise ValueError("Supply at least one batch")
    return dict(
        times=rows,
        median_s={k: float(np.median([t[k] for t in rows])) for k in calls},
        mean_s={k: float(np.mean([t[k] for t in rows])) for k in calls},
        identical=True,
    )
