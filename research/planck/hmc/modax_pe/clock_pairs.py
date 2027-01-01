"""Probe one-representable-step neighbours without altering the original timing population."""

import numpy as np

from .endpoint_batch import checked_result
from .measure import digest


def neighbours(group, block):
    """Cover both signs and all four dynamical coordinates in each 16-row group."""
    if block.dtype != np.float64 or block.shape != (16, 27) or not np.isfinite(block).all():
        raise ValueError("Expected 16 finite FP64 Planck rows")
    i = np.arange(len(block))
    col = (i + group) % 4
    sign = np.where((i // 4 + group // 4) % 2 == 0, 1, -1)
    trial = block.copy()
    trial[i, col] = np.nextafter(trial[i, col], sign * np.inf)
    if not np.isfinite(trial).all() or not np.all((trial != block).sum(axis=1) == 1):
        raise ValueError("Failed to produce one representable change per row")
    return trial, col, sign


def changed(left, right):
    """Compare score changes at fixed foreground parameters and count affected modes."""
    difference = right["parts"] - left["parts"]
    return dict(
        score=difference[:, :3].sum(axis=1),
        plik=difference[:, 0],
        commander=difference[:, 1],
        simall=difference[:, 2],
        prior=difference[:, 3],
        modes=(left["stats"] != right["stats"]).any(-1).sum(-1),
        sky=np.max(np.abs(left["c"] - right["c"]), axis=(1, 2)),
    )


def describe(values):
    x = np.abs(values)
    if x.ndim != 1 or not x.size or not np.isfinite(x).all():
        raise ValueError("Empty or nonfinite change")
    return dict(
        size=int(x.size),
        nonzero=int(np.count_nonzero(x)),
        above_1e_minus_9=int(np.sum(x > 1e-9)),
        above_1e_minus_4=int(np.sum(x > 1e-4)),
        median=float(np.median(x)),
        p99=float(np.percentile(x, 99)),
        maximum=float(x.max()),
    )


def check(folder, log, flat, recorded):
    n = len(flat)
    if (
        n != 72 or len(log["neighbours"]) != n
        or set(log["repeats"]) != {str(i) for i in range(0, n, 12)}
        or log["neighbour_end"] <= log["end"]
    ):
        raise ValueError("Require complete supplementary stress and repeat evaluations")
    result = {}
    for name in log["methods"]:
        samples, columns, signs = [], [], []
        for i, block in enumerate(flat):
            target, col, sign = neighbours(i, block)
            columns.append(col)
            signs.append(sign)

            def load(prefix, section, expected):
                with np.load(folder / f"{prefix}{name}_{i:03d}.npz", allow_pickle=False) as f:
                    np.testing.assert_array_equal(f["rows"], expected)
                    np.testing.assert_array_equal(f["recorded"], recorded[i])
                    data = {k: f[k] for k in ("parts", "c", "stats")}
                record = log[section][str(i)][name]
                delta = checked_result(data, recorded[i], modes=164)
                np.testing.assert_array_equal(delta, record["component_max"])
                if digest(data["stats"]) != record["status_sha256"]:
                    raise ValueError("Inconsistent solver status digest")
                return data

            base = load("", "calls", block)
            samples.append(changed(base, load("adjacent_", "neighbours", target)))
            if i % 12 == 0:
                repeat = load("repeat_", "repeats", block)
                for key, value in base.items():
                    np.testing.assert_array_equal(repeat[key], value)

        fields = {k: np.concatenate([p[k] for p in samples]) for k in samples[0]}
        cols, direction = np.concatenate(columns), np.concatenate(signs)
        worst = int(np.argmax(np.abs(fields["score"])))
        indices = np.unravel_index(worst, flat.shape[:2])
        result[name] = dict(
            overall={k: describe(a) for k, a in fields.items()},
            by_parameter={
                p: describe(fields["score"][cols == j]) for j, p in enumerate(log["names"][:4])
            },
            worst=dict(
                group=int(indices[0]), row=int(indices[1]),
                parameter=log["names"][cols[worst]], direction=int(direction[worst]),
                score=float(fields["score"][worst]),
            ),
        )
    return dict(
        extra_wall_s=log["neighbour_end"] - log["end"],
        repeated_rows_per_method=16 * len(log["repeats"]),
        methods=result,
    )
