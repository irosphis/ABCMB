"""Compare Gaussian proposal ratios at stored endpoints with a fresh reverse solve.

This audit applies to one-step pilot and live rotations. It reads only saved
trajectories. The proposal formula is independent of the integrator replay.
"""

import argparse
import json
from pathlib import Path

import jax
import numpy as np

from .active_frame import Frame, N_ACTIVE, check, initial
from .frame_replay import density


def paired(x, y, gx, gy, lp, target, angle, frame):
    forward, reverse, p, r = density(x, y, gx, gy, angle, frame)
    return target - lp + reverse - forward, p, r


def fresh(folder, idx, count, f, z, x, g, parts, decision, frame, origin, dt):
    """Separate value and momentum terms in a numerical round trip."""
    with np.load(folder / "reverse.npz") as b:
        changes = b["parts"][:, 0] - parts
        kinetic = 0.5 * np.sum(b["p1"] ** 2 - f["p0"] ** 2, axis=-1)
        ratio = b["delta"] + f["delta"]
        residual = ratio - changes.sum(-1) + kinetic
        ulps = (b["trial"][:, 0, :, :6] - x[:, :, :6]) / np.spacing(x[:, :, :6])
        i, j = np.unravel_index(np.argmax(abs(ratio)), ratio.shape)
        actual = f["delta"]
        hypothetical = -b["delta"]
        difference = abs(np.exp(np.minimum(actual, 0)) - np.exp(np.minimum(hypothetical, 0)))
        alt = decision(f["keys"], hypothetical)
        # At a quarter turn the momentum penalty uses the norm of the
        # reverse Gaussian innovation implied by the current endpoint.
        q = z[..., :N_ACTIVE] - origin
        v = f["position"][:, 0, :, :N_ACTIVE] - origin
        _, _, _, innovation = density(
            q, v, g[..., :N_ACTIVE], f["force"][:, 0, :, :N_ACTIVE], dt, frame
        )
        u = (q - frame.center) @ frame.inverse.T
        displacement = (b["position"][:, 0, :, :N_ACTIVE] - z[..., :N_ACTIVE]) @ frame.inverse.T
        transformed = (b["force"][:, 0, :, :N_ACTIVE] - g[..., :N_ACTIVE]) @ frame.factor
        change = (dt / 2) * (transformed + displacement)
        # The reverse replay ends at q plus displacement. The terminal
        # kick therefore changes the returned momentum by this amount.
        mismatch = b["p1"][..., :N_ACTIVE] + f["p0"][..., :N_ACTIVE] - change
        return dict(
            paths=ratio.size,
            exceeding_1e_minus_9=int(np.count_nonzero(abs(ratio) > 1e-9)),
            max_ratio=float(abs(ratio).max()),
            changed_lowe=int(np.count_nonzero(abs(changes[..., 2]) > 1e-9)),
            changed_decisions=int(np.count_nonzero(alt != f["accepted"])),
            max_probability_change=float(difference.max()),
            mean_probability_change=float(difference.mean()),
            max_unexplained_momentum=float(abs(mismatch).max()),
            max_unexplained_ratio=float(abs(residual).max()),
            largest=dict(
                round=int(idx * count + i + 1),
                chain=int(j + 1),
                physical_ulps=ulps[i, j].tolist(),
                max_displacement=float(abs(displacement[i, j]).max()),
                component_change=changes[i, j].tolist(),
                kinetic_change=float(kinetic[i, j]),
                reverse_plus_forward=float(ratio[i, j]),
                max_force_change=float(abs(b["force"][i, 0, j] - g[i, j]).max()),
                accepted=bool(f["accepted"][i, j]),
                original_probability=float(f["prob"][i, j]),
                probability_change=float(difference[i, j]),
                reverse_innovation_norm=float(np.linalg.norm(innovation[i, j])),
                coordinate_norm=float(np.linalg.norm(u[i, j])),
            ),
        )


def audit(folder):
    s = json.loads((folder / "summary.json").read_text())
    pilot = (
        s.get("pilot_kicks") and s.get("linear_response") and s.get("integrator") == "split"
    )
    live = (
        s.get("integrator") == "live_rotation"
        and s.get("retained_columns")
        and s.get("separate_foreground")
        and s.get("live_band")
        and not s.get("pilot_kicks")
    )
    if not (
        (pilot or live)
        and s.get("warm_frame")
        and s["steps"] == 1
        and s["completed"] == s["blocks"] * s["block"]
        and s["endpoint_lowE"] == "SimAll table"
        and not s["lens_reconstruction"]
        and jax.config.x64_enabled
    ):
        raise ValueError("Require a complete fitted physical rotation and x64 JAX")
    record = check(folder, s, s["completed"] // 4)
    fitted = Frame(*(np.asarray(record[k]) for k in Frame._fields))

    def read(name):
        with np.load(folder / (name + ".npz")) as f:
            return dict(f)

    origin = read("metric")["origin"][:, :N_ACTIVE]
    state = read("initial")
    decision = jax.jit(
        jax.vmap(
            jax.vmap(lambda k, d: jax.random.bernoulli(k, jax.numpy.exp(jax.numpy.minimum(d, 0.0))))
        )
    )
    metrics = dict(log_ratio=0.0, forward_momentum=0.0, reverse_momentum=0.0, probability=0.0)
    total = changed = 0
    for idx in range(s["blocks"]):
        f = read(f"block_{idx:04d}")

        def prev(key, after):
            return np.concatenate((state[key][None], f[after][:-1]))

        z, x, g = prev("z", "z"), prev("x", "x"), prev("force", "fg_force")
        parts, lp = prev("parts", "retained"), prev("value", "logp")
        frame = initial() if idx * s["block"] < s["frame_rounds"] else fitted
        y = f["position"][:, 0]
        np.testing.assert_array_equal(z[..., N_ACTIVE:], y[..., N_ACTIVE:])
        ratio, p, r = paired(
            z[..., :N_ACTIVE] - origin,
            y[..., :N_ACTIVE] - origin,
            g[..., :N_ACTIVE],
            f["force"][:, 0, :, :N_ACTIVE],
            lp,
            f["parts"][:, 0].sum(-1) + f["ld"][:, 0],
            s["dt"],
            frame,
        )
        for key, d in dict(
            log_ratio=ratio - f["delta"],
            forward_momentum=p - f["p0"][..., :N_ACTIVE],
            reverse_momentum=r + f["p1"][..., :N_ACTIVE],
            probability=np.exp(np.minimum(ratio, 0)) - f["prob"],
        ).items():
            if not np.isfinite(d).all():
                raise ArithmeticError("Nonfinite endpoint proposal density")
            metrics[key] = max(metrics[key], float(np.max(abs(d))))
        total += ratio.size
        changed += int(np.count_nonzero(decision(f["keys"], ratio) != f["accepted"]))
        state = {
            k: f[name][-1]
            for k, name in zip(
                ("z", "x", "force", "parts", "value"),
                ("z", "x", "fg_force", "retained", "logp"),
                strict=True,
            )
        }
    if changed or max(metrics.values()) > 2e-9 or total != s["completed"] * s["chains"]:
        raise ArithmeticError(f"Stored proposal discrepancy {changed} {metrics}")
    return dict(
        stream_sha256=s["stream_sha256"],
        decisions=total,
        changed=changed,
        max_abs=metrics,
        fresh=fresh(folder, idx, s["block"], f, z, x, g, parts, decision, frame, origin, s["dt"]),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("folders", nargs="+", type=Path)
    a = p.parse_args()
    reports = [audit(f) for f in a.folders]
    a.out.write_text(json.dumps(reports, indent=2, allow_nan=False) + "\n")
