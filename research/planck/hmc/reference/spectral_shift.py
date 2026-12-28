"""Attribute a matched CLASS reweighting to spectra and multipole intervals."""

import argparse
import itertools
import json
from pathlib import Path

import jax
import numpy as np

EDGES = (30, 200, 600, 1000, 1500, 2000, 2509)
CHANNELS = ("TT", "EE", "BB", "TE")


def path_shifts(x, terms, log_start=None):
    """Integrate Cov_s(x, d_i) with weights proportional to exp(log_start + s sum_i d_i)."""
    x = np.asarray(x)
    scale = x.std(0, ddof=1)
    if not np.all(scale > 0.0):
        raise ValueError("All coordinates must vary")
    z = (x - x.mean(0)) / scale
    total = terms.sum(-1)
    if log_start is None:
        log_start = np.zeros_like(total)

    def weights_at(s):
        a = log_start + s * total
        p = np.exp(a - a.max())
        return p / p.sum()

    nodes, weights = np.polynomial.legendre.leggauss(16)
    result = np.zeros((x.shape[1], terms.shape[1]))
    for s, w in zip((nodes + 1) / 2, weights / 2, strict=True):
        p = weights_at(s)
        result += w * ((z - p @ z) * p[:, None]).T @ terms
    exact = (weights_at(1.0) - weights_at(0.0)) @ z
    np.testing.assert_allclose(result.sum(-1), exact, rtol=1.0e-9, atol=1.0e-11)
    return result


def endpoints(folder, rounds):
    """Track the physical coordinates actually passed to each accepted solve.

    A stored x comes from decoding the final latent state. A fused proposal
    can return a y several ulps away from that x despite identical logits.
    Only the original sampler without conditional foreground steps is used here.
    """
    if __package__:
        from .samples import blocks
    else:
        from samples import blocks

    with np.load(folder / "seed.npz") as seed:
        y, raw = seed["x"], seed["parts"]
    result = {}
    index = 0
    for block in blocks(folder):
        if "fg_accept" in block:
            raise ValueError("Replay requires the original joint-only chain")
        for i, yes in enumerate(block["accept"]):
            index += 1
            y = np.where(yes[:, None], block["y"][i], y)
            raw = np.where(yes[:, None], block["raw"][i], raw)
            if index in rounds:
                x = block["x"][i]
                np.testing.assert_array_equal(block["parts"][i], raw)
                np.testing.assert_allclose(x, y, rtol=1.0e-13, atol=2.0e-12)
                result[index] = x, y, raw
    if set(result) != rounds:
        raise ValueError("Missing originating round")
    return result


def replay_changes(solved, x, base, current):
    stored, y, raw = solved
    np.testing.assert_array_equal(stored, x)
    np.testing.assert_array_equal(raw[:, :3], base)
    shift = np.max(abs(x[:, :6] - y[:, :6]) / abs(np.spacing(y[:, :6])), axis=1)
    if not np.isfinite(shift).all() or np.any(shift > 2):
        raise ArithmeticError("Unexpected cosmology round trip")
    same = shift == 0
    np.testing.assert_allclose(current[same], base[same], rtol=0.0, atol=1.0e-7)
    if not np.isfinite(current).all():
        raise ArithmeticError("Nonfinite replay")
    return np.column_stack((shift, current - base))


def summarize_changes(pairs):
    x = np.concatenate(pairs)
    same = x[:, 0] == 0
    diff = np.abs(x[:, 1:])
    return {
        "identical_cosmologies": int(same.sum()),
        "changed_cosmologies": int((~same).sum()),
        "max_ulp": float(x[:, 0].max()),
        "max_abs_identical": diff[same].max(axis=0, initial=0.0).tolist(),
        "max_abs_changed": diff[~same].max(axis=0, initial=0.0).tolist(),
        "above_1e_7": int((diff.max(axis=1) > 1.0e-7).sum()),
    }


def gather(folder, audit, replay, optimized=False, origin=None, changes=None):
    """The original audit contains proposals. Retain only matching spectra."""
    selected = []
    paths = sorted(folder.glob("row_*.npz"))
    if origin:
        solved = endpoints(origin, {int(path.stem.split("_")[1]) for path in paths})
    for path in paths:
        index = int(path.stem.split("_")[1])
        with np.load(path) as f:
            x, ref = f["x"], f["c"]
            truth, base = f["cobaya"][:, :3], f["abcmb"][:, :3]
        start = np.zeros(len(x))
        if audit:
            source = audit / f"spectra_{index - 1:06d}.npz"
            if not source.is_file():
                continue
            with np.load(source) as f:
                mask = np.max(np.abs(x - f["x"]), axis=-1) < 1.0e-10
                direct = f["c"]
                np.testing.assert_allclose(base[mask], f["raw"][mask, :3], rtol=0.0, atol=1.0e-9)
        else:
            with np.load(replay / path.name) as f:
                np.testing.assert_array_equal(x, f["x"])
                prefix = "new_" if optimized else ""
                direct = f[prefix + "c"]
                actual = f[prefix + "parts"][:, :3]
                if origin:
                    changes.append(replay_changes(solved[index], x, base, f["parts"][:, :3]))
                else:
                    np.testing.assert_allclose(f["parts"][:, :3], base, atol=1.0e-7, rtol=0.0)
                start = (actual - base).sum(-1)
                base = actual
                mask = np.ones(len(x), dtype=bool)
        for i in np.flatnonzero(mask):
            selected.append((index, i, x[i], direct[i], ref[i], truth[i] - base[i], start[i]))
    if len(selected) < 2:
        raise ValueError("Insufficient matching endpoint spectra")
    return tuple(map(np.stack, zip(*selected, strict=True)))


def partition(points, direct, reference, parts, score):
    """For quadratic Plik the midpoint rule is exact in spectrum space."""

    @jax.jit
    def gradient(x, mid):
        return jax.grad(lambda c: score(x, c)[:, 0].sum())(mid)

    groups = [
        (channel, left, right) for channel in (0, 1, 3) for left, right in itertools.pairwise(EDGES)
    ]
    names = [f"{CHANNELS[ch]}_{lo}_{hi - 1}" for ch, lo, hi in groups] + ["Commander", "SimAll"]
    output, distance = [], []
    for offset in range(0, len(points), 4):
        idx = np.minimum(offset + np.arange(4), len(points) - 1)
        n = min(4, len(points) - offset)
        a, b = direct[idx], reference[idx]
        g = np.asarray(gradient(points[idx], (a + b) * 0.5))
        delta = (b - a) * g
        split = np.column_stack([delta[:, ch, lo:hi].sum(-1) for ch, lo, hi in groups])
        np.testing.assert_allclose(split.sum(-1), parts[idx, 0], rtol=1.0e-7, atol=2.0e-7)
        output.append(np.column_stack((split, parts[idx, 1:]))[:n])
        ell = np.arange(2509)
        distance.append(((b - a) * (ell * (ell + 1) / (2 * np.pi)))[:n])
    return names, np.concatenate(output), np.concatenate(distance)


def evaluate(data, folder, audit, replay, optimized=False, origin=None):
    from target import build_target

    if jax.default_backend() != "cpu" or not jax.config.x64_enabled:
        raise RuntimeError("Use FP64 in a standalone CPU JAX process")
    spec = json.loads((Path(__file__).resolve().parents[2] / "nuisance.json").read_text())
    names, _, _, score, _ = build_target(data, spec)
    changes = []
    rounds, chains, points, direct, ref, values, start = gather(
        folder, audit, replay, optimized, origin, changes
    )
    print("Matched", len(points), "positions", flush=True)
    report = attribute(names, score, rounds, chains, points, direct, ref, values, start)
    report.update(
        selection="accepted audit subset" if audit else "all paired positions",
        source="optimized" if optimized else "original",
        destination="CLASS",
    )
    if changes:
        report["replay_changes"] = summarize_changes(changes)
    print(report["selection"], report["sd_shift"], report["max_closure"], flush=True)
    return report


def attribute(names, score, rounds, chains, points, direct, ref, values, start):
    """Resolve a paired log likelihood difference into multipole bands.

    The log weight at the start of the path is relative to the posterior
    that supplied the physical positions. Both endpoint scores must use
    exactly those positions, including foreground and calibration values.
    """
    labels, terms, delta = partition(points, direct, ref, values, score)
    shifts = path_shifts(points[:, :6], terms, start)
    totals = path_shifts(points[:, :6], values, start)
    np.testing.assert_allclose(shifts.sum(-1), totals.sum(-1), rtol=1.0e-6, atol=5.0e-8)
    by_channel = {}
    for name in ("TT", "EE", "TE", "Commander", "SimAll"):
        idx = [i for i, label in enumerate(labels) if label.split("_")[0] == name]
        by_channel[name] = shifts[:, idx].sum(-1).tolist()
    start_weights = np.exp(start - start.max())
    start_weights /= start_weights.sum()
    return {
        "positions": len(points),
        "max_initial_change": float(abs(start).max()),
        "initial_kish_fraction": float(1.0 / (len(start) * np.dot(start_weights, start_weights))),
        "counts": np.bincount(chains).tolist(),
        "first": int(rounds.min()),
        "last": int(rounds.max()),
        "parameters": names[:6],
        "terms": labels,
        "sd_shift": shifts.sum(-1).tolist(),
        "by_band": shifts.tolist(),
        "by_channel": by_channel,
        "term_sd": terms.std(0).tolist(),
        "spectra": CHANNELS,
        "max_abs_Dl": np.max(abs(delta), axis=(0, 2)).tolist(),
        "max_closure": float(np.max(abs(terms.sum(1) - values.sum(1)))),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--paired", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--audit", type=Path)
    mode.add_argument("--replay", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--optimized", action="store_true")
    parser.add_argument("--origin", type=Path, help="Verify round trips against the original chain")
    args = parser.parse_args()
    if args.optimized and not args.replay:
        parser.error("The optimized endpoint requires a matched replay")
    if args.origin and not args.replay:
        parser.error("Tracking the original proposal requires a replay")
    result = evaluate(args.data, args.paired, args.audit, args.replay, args.optimized, args.origin)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
