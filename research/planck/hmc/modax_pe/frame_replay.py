"""Estimate the effect of one frozen frame on one-step motion using saved physical proposals.

This is conditional importance sampling on the proposal distribution.
It estimates acceptance rates and mean squared jumps at the observed
starting points. It cannot supply a new chain, an ESS or a wall time.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from .active_frame import Frame, N_ACTIVE, check, estimate, initial


def norm2(x):
    return np.sum(x * x, axis=-1)


def density(x, y, gx, gy, dt, frame):
    """Forward and reverse log proposal densities up to a common Gaussian constant."""
    c, s = np.cos(dt), np.sin(dt)
    if abs(s) < 1e-10:
        raise ValueError("The proposal must have a nonsingular momentum-to-position map")
    u = (x - frame.center) @ frame.inverse.T
    v = (y - frame.center) @ frame.inverse.T
    p = (v - c * u) / s - (dt / 2) * (gx @ frame.factor + u)
    r = (u - c * v) / s - (dt / 2) * (gy @ frame.factor + v)
    volume = np.log(np.diag(frame.factor) * abs(s)).sum()
    return -norm2(p) / 2 - volume, -norm2(r) / 2 - volume, p, r


def across_chains(value):
    means = value.mean(axis=0)
    return dict(mean=float(means.mean()), se=float(means.std(ddof=1) / np.sqrt(len(means))))


def transferred(folder, other, info, rounds, discard):
    """Use the actual frozen frame of a second run with the same physical map."""
    extra = json.loads((other / "summary.json").read_text())
    for key in ("names", "chains", "block", "blocks", "dt", "endpoint_lowE", "center", "scales"):
        if info[key] != extra[key]:
            raise ValueError(f"Incompatible pilot run at {key}")
    if extra["frame_rounds"] != rounds or extra["completed"] < rounds:
        raise ValueError("Missing or mismatched frozen prefix")
    if info["pilot_bank"]["sha256"] != extra["pilot_bank"]["sha256"]:
        raise ValueError("The physical response bank must be identical")
    with np.load(folder / "metric.npz") as a, np.load(other / "metric.npz") as b:
        if set(a.files) != set(b.files):
            raise ValueError("Different physical parameter maps")
        for key in a:
            np.testing.assert_array_equal(a[key], b[key])
    record = check(other, extra, discard)
    return Frame(*(np.array(record[k]) for k in Frame._fields)), record


def prefix_comparison(folder, other, info, rounds):
    """Distinguish equal inputs and innovations from an identical prefix."""
    if rounds % info["block"]:
        raise ValueError("Unsealed frame prefix")
    with np.load(folder / "initial.npz") as a, np.load(other / "initial.npz") as b:
        for field in ("x", "z", "template"):
            np.testing.assert_array_equal(a[field], b[field])
        parts = dict(zip(info["components"], np.abs(a["parts"] - b["parts"]).max(0).tolist()))
        ell = np.arange(a["c"].shape[-1])
        dl = np.abs(a["c"] - b["c"]) * (ell * (ell + 1) / (2 * np.pi))
        sky = dict(zip(("TT", "EE", "BB", "TE"), dl.max((0, 2)).tolist(), strict=True))
    mismatch = {"accepted": [], "fg_accept": []}
    for i in range(rounds // info["block"]):
        name = f"block_{i:04d}.npz"
        with np.load(folder / name) as x, np.load(other / name) as y:
            for key in ("keys", "p0"):
                np.testing.assert_array_equal(x[key], y[key])
            for key in mismatch:
                mismatch[key].append(x[key] != y[key])
    diff = {key: np.concatenate(val) for key, val in mismatch.items()}
    for val in diff.values():
        if val.shape != (rounds, info["chains"]):
            raise ValueError("Missing prefix decisions")
    return dict(
        initial_max_score_change=parts,
        initial_max_abs_dl=sky,
        changed={key: int(val.sum()) for key, val in diff.items()},
        first_changed_round={
            key: int(np.where(val)[0][0] + 1) if val.any() else None for key, val in diff.items()
        },
    )


def motion(folder, rounds, *, fit_stream=None):
    info = json.loads((folder / "summary.json").read_text())
    discard = info["completed"] // 4
    if not (
        info.get("pilot_kicks")
        and info["separate_foreground"]
        and info["integrator"] == "split"
        and info["steps"] == 1
        and info["completed"] == info["blocks"] * info["block"]
        and info["endpoint_lowE"] == "SimAll table"
        and not info.get("frame_rounds")
        and not info.get("warm_frame")
        and 0 < rounds <= discard
        and info["chains"] > 1
    ):
        raise ValueError("Require a complete fixed-basis split pilot stream with original lowE")
    if fit_stream is not None:
        frame, record = transferred(folder, fit_stream, info, rounds, discard)
    else:
        frame, record = estimate(folder, rounds, info["block"], info["chains"])
    with np.load(folder / "metric.npz", allow_pickle=False) as data:
        origin = data["origin"][:, :N_ACTIVE]
    pieces = []
    for i in range(info["blocks"]):
        with np.load(folder / f"block_{i:04d}.npz", allow_pickle=False) as data:
            chunks = {
                k: data[k][..., :N_ACTIVE]
                for k in ("position", "force", "fg_force", "z", "trial", "x", "p0", "p1")
            }
            chunks.update({k: data[k] for k in ("delta", "prob", "accepted", "logp")})
            chunks["target"] = data["parts"][:, 0].sum(-1) + data["ld"][:, 0]
            if not all(np.isfinite(a).all() for a in chunks.values()):
                raise ValueError("Nonfinite archived trajectory")
            pieces.append(chunks)
    rows = {k: np.concatenate([b[k] for b in pieces]) for k in pieces[0]}

    def before(k):
        return rows[k][discard - 1 : -1]

    def current(k):
        return rows[k][discard:]

    x, gx = before("z") - origin, before("fg_force")
    y, gy = current("position")[:, 0] - origin, current("force")[:, 0]
    logpi = current("target") - before("logp")
    f, r, p, rev = density(x, y, gx, gy, info["dt"], initial())
    for got, want in (
        (p, current("p0")),
        (rev, -current("p1")),
        (logpi + r - f, current("delta")),
        (np.exp(np.minimum(0, logpi + r - f)), current("prob")),
    ):
        np.testing.assert_allclose(got, want, atol=2e-10, rtol=1e-11)

    f1, r1, _, _ = density(x, y, gx, gy, info["dt"], frame)
    w = np.exp(f1 - f)
    a = current("prob")
    accepted = current("accepted")
    # Unnormalized expectations under the original proposal distribution.
    mass = np.exp(np.minimum(f1, logpi + r1) - f)
    prev = before("x")
    trial = current("trial")[:, 0]
    post = current("x")
    np.testing.assert_allclose(
        post, np.where(accepted[..., None], trial, prev), atol=1e-10, rtol=1e-12
    )
    standard = prev.std((0, 1))
    center = prev.mean((0, 1))
    old = (prev - center) / standard
    proposed = (trial - center) / standard
    retained = (post - center) / standard
    jump = (proposed - old) ** 2
    moments = {}
    for j, name in enumerate(info["names"][:N_ACTIVE]):
        u, v, z = [t[..., j] for t in (old, proposed, retained)]
        terms = dict(proposal=u * v, mh=u * (1 - a) * (u - v), coin=u * (accepted - a) * (v - u))
        np.testing.assert_allclose(sum(terms.values()), u * z, atol=3e-9, rtol=1e-10)
        moments[name] = dict(
            lag_product=float((u * z).mean()),
            lag_parts={k: float(t.mean()) for k, t in terms.items()},
            original_esjd=across_chains(a * jump[..., j]),
            fitted_esjd=across_chains(mass * jump[..., j]),
            change=across_chains((mass - a) * jump[..., j]),
        )
    audit = {}
    if fit_stream is not None:
        audit["prefix"] = prefix_comparison(folder, fit_stream, info, rounds)
        audit["frame_stream_sha256"] = json.loads((fit_stream / "summary.json").read_text())[
            "stream_sha256"
        ]
    return dict(
        **audit,
        stream_sha256=info["stream_sha256"],
        warmup_sha256=record["centered_sha256"],
        frame_rounds=rounds,
        discard=discard,
        proposals=int(w.size),
        weight=across_chains(w),
        max_weight=float(w.max()),
        relative_weight_ess=float(w.mean() ** 2 / np.mean(w**2)),
        original_acceptance=across_chains(a),
        fitted_acceptance=across_chains(mass),
        parameters=moments,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stream", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rounds", type=int, required=True)
    parser.add_argument(
        "--fit-stream", type=Path, help="Use the frozen coordinates of a matched pilot run"
    )
    args = parser.parse_args()
    result = motion(args.stream, args.rounds, fit_stream=args.fit_stream)
    args.output.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
