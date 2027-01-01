"""One fixed change of active HMC coordinates after a discarded warmup prefix.

This file only requires NumPy, including during replay on a CPU. The stored
position, physical transformation and score stay in the original coordinates.
"""

import hashlib
import json
from typing import NamedTuple

import numpy as np


N_ACTIVE = 9


class Frame(NamedTuple):
    center: np.ndarray
    factor: np.ndarray
    inverse: np.ndarray


def initial():
    return Frame(np.zeros(N_ACTIVE), np.eye(N_ACTIVE), np.eye(N_ACTIVE))


def fit(centered):
    """Use all post-decision states in a rectangular prefix, including repeats."""
    if (
        centered.ndim != 3
        or centered.shape[-1] != N_ACTIVE
        or centered.dtype != np.float64
        or not np.isfinite(centered).all()
    ):
        raise ValueError("Expected finite FP64 round-by-chain active coordinates")
    x = np.ascontiguousarray(centered).reshape(-1, N_ACTIVE)
    if len(x) <= N_ACTIVE:
        raise ValueError("Too few active positions to estimate a full-rank covariance")
    center = x.mean(0)
    cov = np.cov(x, rowvar=False)
    if not np.isfinite(cov).all() or np.linalg.matrix_rank(cov) != N_ACTIVE:
        raise ValueError("Singular or nonfinite warmup covariance")
    factor = np.linalg.cholesky(cov)
    inverse = np.linalg.solve(factor, np.eye(N_ACTIVE))
    np.testing.assert_allclose(factor @ inverse, np.eye(N_ACTIVE), rtol=0, atol=1e-11)
    return Frame(center, factor, inverse)


def estimate(folder, rounds, block, chains):
    """Only read sealed prefix blocks. Each chain has its own whitening origin."""
    if rounds <= 0 or block <= 0 or rounds % block or chains < 1:
        raise ValueError("A complete, nonempty set of warmup blocks is required")
    with np.load(folder / "metric.npz", allow_pickle=False) as data:
        origin = data["origin"][:, :N_ACTIVE]
    if origin.shape != (chains, N_ACTIVE) or origin.dtype != np.float64:
        raise ValueError("Invalid per-chain origin")
    samples = []
    for index in range(rounds // block):
        with np.load(folder / f"block_{index:04d}.npz", allow_pickle=False) as data:
            z = data["z"][..., :N_ACTIVE]
        if z.shape != (block, chains, N_ACTIVE) or z.dtype != np.float64:
            raise ValueError("Incomplete active position history")
        samples.append(z - origin)
    x = np.ascontiguousarray(np.concatenate(samples))
    frame = fit(x)
    data = dict(
        rounds=rounds,
        chains=chains,
        centered_sha256=hashlib.sha256(x.astype("<f8", copy=False).tobytes()).hexdigest(),
        center=frame.center.tolist(),
        factor=frame.factor.tolist(),
        inverse=frame.inverse.tolist(),
    )
    return frame, data


def freeze(folder, rounds, block, chains, *, resume=None):
    """Rebuild a resumed geometry and refuse a different numerical frame."""
    frame, record = estimate(folder, rounds, block, chains)
    if resume is not None:
        previous = json.loads((resume / "summary.json").read_text())
        if previous.get("warm_frame") != record:
            raise ValueError("Inconsistent frozen warmup frame in the resumed stream")
    return frame, record


def check(folder, report, discard):
    """Replay the warmup and verify that adaptation ended before retained draws."""
    rounds = report.get("frame_rounds", 0)
    record = report.get("warm_frame")
    if not rounds and record is None:
        return None
    pilot = report.get("pilot_kicks") and report.get("pipeline_rounds")
    live = report.get("integrator") == "live_rotation" and report.get("retained_columns")
    if not (0 < rounds <= discard and (pilot or live)):
        raise ValueError("Warmup frame cannot adapt within the retained chain")
    frame, expected = estimate(folder, rounds, report["block"], report["chains"])
    if not record or any(record[k] != expected[k] for k in ("rounds", "chains", "centered_sha256")):
        raise ValueError("Warmup prefix does not match the recorded frame")
    # CPU analysis can use a different implementation of LAPACK.
    for field in Frame._fields:
        np.testing.assert_allclose(record[field], getattr(frame, field), atol=1e-12, rtol=1e-12)
    return record
