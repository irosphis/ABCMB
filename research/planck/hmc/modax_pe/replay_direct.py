"""Reconstruct every substep and BlackJAX acceptance test on CPU."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from dynamics import amplitude_coordinates, coordinates, refresh
from foreground import FIXED
from reference.cost import telemetry


def trace(
    initial,
    blocks,
    dt,
    seed,
    physical,
    *,
    origin=None,
    foreground=False,
    kick_scale=None,
    inner_steps=1,
    separate_foreground=False,
    tau_kick=False,
    pilot_kicks=False,
    live_rotation=False,
    warm_frame=None,
):
    """Use only stored forces and components, without rerunning the solver."""
    q = initial["z"]
    force = initial["force"]
    parts = initial["parts"]
    lp = parts.sum(-1) + initial["ld"]
    np.testing.assert_allclose(lp, initial["value"], rtol=0.0, atol=1.0e-10)
    key = jax.random.PRNGKey(seed)
    errors = {}
    accepts = changed = trials = 0
    probabilities = []
    energy, jumps, motion = [], [], []
    changes = dict(gained=0, lost=0)
    max_delta = 0.0
    decisions = jax.jit(jax.vmap(jax.random.bernoulli))
    if kick_scale is not None and (origin is None or kick_scale != 2**24):
        raise ValueError("Unexpected interior probe grid")
    if inner_steps < 1 or (inner_steps != 1 and origin is None):
        raise ValueError("Nested steps require a split trajectory")
    if separate_foreground and (not foreground or origin is None or inner_steps != 1):
        raise ValueError("Require conditional foreground moves after a restricted split orbit")
    if tau_kick and not separate_foreground:
        raise ValueError("Only the restricted foreground orbit can omit early residuals")
    if pilot_kicks and live_rotation:
        raise ValueError("A live rotation cannot reuse a pilot response")
    endpoint_kicks = pilot_kicks or live_rotation
    if endpoint_kicks and (not separate_foreground or tau_kick or kick_scale is not None):
        raise ValueError("An endpoint rotation needs a separate foreground update and no probes")
    active = FIXED if separate_foreground else q.shape[1]
    moves = np.arange(q.shape[1]) < active
    stored_q = q
    conditional = None
    if foreground:
        from .conditional_replay import validator

        conditional, counts = validator(seed, len(q))

    def check(label, actual, ref, tol=5.0e-10):
        actual, ref = np.asarray(actual), np.asarray(ref)
        if not np.isfinite(actual).all() or not np.isfinite(ref).all():
            raise ArithmeticError(f"Nonfinite {label}")
        err = float(np.max(abs(actual - ref)))
        errors[label] = max(errors.get(label, 0.0), err)
        np.testing.assert_allclose(actual, ref, atol=tol, rtol=1.0e-12, err_msg=label)

    if warm_frame:
        if not endpoint_kicks:
            raise ValueError("A fitted frame is only supported for endpoint kicks")
        b = np.asarray(warm_frame["factor"])
        center = origin[:, :active] + warm_frame["center"]
        cov = b @ b.T
    for record in blocks:
        for i in range(len(record["p0"])):
            key, keys, start = refresh(key, jnp.asarray(q), jnp.asarray(lp), jnp.asarray(force))
            np.testing.assert_array_equal(keys, record["keys"][i])
            p = np.asarray(start.momentum)
            check("momentum", record["p0"][i], p)
            y, g = q, force
            length = record["position"].shape[1]
            if endpoint_kicks and length != 1:
                raise ValueError("An endpoint rotation has no intermediate solver calls")
            if separate_foreground:
                fixed = record["position"][i, :, :, active:]
                np.testing.assert_array_equal(
                    fixed, np.broadcast_to(stored_q[:, active:], fixed.shape)
                )
                np.testing.assert_array_equal(
                    record["p1"][i, :, active:], record["p0"][i, :, active:]
                )
            if inner_steps > 1:
                if (length - 1) % inner_steps:
                    raise ValueError("Partial inner step sequence")
                for key_name in ("trial", "position"):
                    fixed = record[key_name][i, :-1, :, :6].reshape(-1, inner_steps, len(q), 6)
                    np.testing.assert_array_equal(fixed, np.broadcast_to(fixed[:, :1], fixed.shape))
            fitted = warm_frame and trials >= warm_frame["rounds"] * len(q)
            for step in range(length):
                if fitted:
                    # Independent drift in the original coordinates, using
                    # the covariance for the impulse and solving for velocity.
                    u = y[:, :active] - center
                    velocity = p[:, :active] @ b.T + 0.5 * dt * (u + g[:, :active] @ cov)
                    c, s = np.cos(dt), np.sin(dt)
                    y, p = y.copy(), p.copy()
                    y[:, :active] = center + c * u + s * velocity
                    p[:, :active] = np.linalg.solve(b, (c * velocity - s * u).T).T
                elif origin is None:
                    p = p + 0.5 * dt * g
                    y = y + dt * p
                else:
                    if endpoint_kicks:
                        p = p + np.where(moves, 0.5 * dt * (g + y - origin), 0.0)
                        angle = dt
                    else:
                        # Replay adjacent half rotations as one full angle in NumPy.
                        angle = 0.5 * dt if step in (0, length - 1) else dt
                    if inner_steps > 1:
                        slow = angle if step % inner_steps == 0 else 0.0
                        angle = np.where(np.arange(y.shape[-1]) < 6, slow, angle / inner_steps)
                    c, s = np.cos(angle), np.sin(angle)
                    u = y - origin
                    shifted, rotated = origin + c * u + s * p, c * p - s * u
                    if separate_foreground:
                        shifted = np.where(moves, shifted, y)
                        rotated = np.where(moves, rotated, p)
                    y, p = shifted, rotated
                check("drift", record["position"][i, step], y)
                query = y
                if kick_scale is not None and step < length - 1:
                    # The stored FP64 drift was just checked against the
                    # independent NumPy trajectory. Its bit pattern selects
                    # the cell even when the two arithmetic orders straddle a tie.
                    raw = record["position"][i, step]
                    query = np.rint(raw * kick_scale) / kick_scale
                x, ld = physical(query)
                check("inputs", record["trial"][i, step], x)
                check("log_jacobian", record["ld"][i, step], ld)
                g = record["force"][i, step]
                if fitted:
                    endpoint = np.linalg.solve(b, (y[:, :active] - center).T).T
                    p[:, :active] += 0.5 * dt * (g[:, :active] @ b + endpoint)
                elif origin is None:
                    p = p + 0.5 * dt * g
                elif endpoint_kicks:
                    p = p + np.where(moves, 0.5 * dt * (g + y - origin), 0.0)
                elif step < length - 1:
                    impulse = (dt / inner_steps) * (g + y - origin)
                    if tau_kick:
                        check("omitted_impulses", g[:, :3], origin[:, :3] - y[:, :3])
                        impulse = np.where(np.arange(q.shape[1]) < 3, 0.0, impulse)
                    updated = p + impulse
                    p = np.where(moves, updated, p) if separate_foreground else updated
                else:
                    np.testing.assert_array_equal(g, np.zeros_like(g))
            check("kick", record["p1"][i], p)
            raw = record["parts"][i, -1]
            proposed = raw.sum(-1) + ld
            ratio = proposed - lp + 0.5 * np.sum(np.asarray(start.momentum) ** 2 - p**2, axis=-1)
            check("ratio", record["delta"][i], ratio)
            prob = np.exp(np.minimum(0.0, ratio))
            check("probability", record["prob"][i], prob)
            take = np.asarray(decisions(keys, prob))
            np.testing.assert_array_equal(take, record["accepted"][i])
            other = ratio - raw[:, 2] + parts[:, 2]
            alternate = np.asarray(decisions(keys, np.exp(np.minimum(0.0, other))))
            changed += int(np.sum(take != alternate))
            changes["gained"] += int(np.sum(take & ~alternate))
            changes["lost"] += int(np.sum(~take & alternate))
            energy.extend(other.tolist())
            jumps.extend((raw[:, 2] - parts[:, 2]).tolist())
            motion.extend((np.sum((y - q) ** 2, axis=-1) * take).tolist())
            trials += len(take)
            accepts += int(take.sum())
            probabilities.extend(prob.tolist())
            max_delta = max(max_delta, float(np.max(abs(ratio))))
            q = np.where(take[:, None], y, q)
            force = np.where(take[:, None], g, force)
            parts = np.where(take[:, None], raw, parts)
            lp = np.where(take, proposed, lp)
            if conditional is not None:
                q, lp, parts = conditional(record, i, (q, lp, parts), take, physical, check)
                if origin is None or endpoint_kicks:
                    refreshed = record["fg_force"][i]
                    unchanged = ~record["fg_accept"][i]
                    np.testing.assert_array_equal(refreshed[unchanged], force[unchanged])
                    force = refreshed
            stored_q = record["z"][i]
            check("retained_position", stored_q, q)
            check("retained_physical", record["x"][i], physical(q)[0])
            check("retained_parts", record["retained"][i], parts)
            check("retained_logp", record["logp"][i], lp)
    if trials == 0:
        raise ValueError("No completed decisions")
    return dict(
        **({"foreground": counts} if conditional is not None else {}),
        decisions=trials,
        acceptances=accepts,
        mean_probability=float(np.mean(probabilities)),
        changed_without_lowE=changed,
        effect_of_including_lowE=changes,
        smooth_log_ratio_rms=float(np.sqrt(np.mean(np.square(energy)))),
        lowE_change_rms=float(np.sqrt(np.mean(np.square(jumps)))),
        mean_squared_jump_in_z=float(np.mean(motion)),
        final_force_sha256=sha256(np.ascontiguousarray(force).tobytes()).hexdigest(),
        maximum_abs_log_ratio=max_delta,
        errors=errors,
    )


def audit(folder, samples):
    report = json.loads((folder / "summary.json").read_text())
    if report["completed"] != report["block"] * report["blocks"] or "end" not in report:
        raise ValueError("Incomplete direct benchmark")
    names = report["names"]
    spec = json.loads((Path(__file__).parents[2] / "nuisance.json").read_text())
    center, scale = np.asarray(report["center"]), np.asarray(report["scales"])
    encode, decode = coordinates(names, center, scale, spec)
    if report.get("amplitude"):
        _, decode = amplitude_coordinates(encode, decode, center, scale)
    with np.load(folder / "metric.npz", allow_pickle=False) as f:
        shift, root = f["shift"], f["root"]
        origin = None
        live_rotation = report.get("integrator") == "live_rotation"
        if live_rotation and not (
            report.get("live_band")
            and report["steps"] == 1
            and report.get("retained_columns")
            and report.get("separate_foreground")
            and not report.get("pilot_kicks")
        ):
            raise ValueError("A live rotation requires one joint evaluation and cached columns")
        if report.get("integrator") == "split" or live_rotation:
            origin = f["origin"]
            if (
                sha256(np.ascontiguousarray(origin).tobytes()).hexdigest()
                != report["origin_sha256"]
            ):
                raise ValueError("Inconsistent rotation center")
            np.testing.assert_allclose(
                shift + origin @ root.T,
                np.broadcast_to(f["pilot_mean"], shift.shape),
                atol=1e-11,
                rtol=0,
            )

    if sha256(np.ascontiguousarray(root).tobytes()).hexdigest() != report["metric_sha256"]:
        raise ValueError("The preconditioner differs from the recorded metric")
    if len(report["series"]) != report["blocks"]:
        raise ValueError("Missing performance record")

    @jax.jit
    def physical(q):
        return decode(q @ root.T + shift)[:2]

    foreground = bool(report.get("foreground"))
    if foreground:
        from .conditional_replay import check_sky

        if bool(report.get("retained_columns")) != (origin is None or live_rotation):
            raise ValueError("Inconsistent derivative cache for the conditional update")

        if (
            not np.all(root[:9, 9:] == 0)
            or report["spectra"] != "first orbit per block plus one conditional foreground sky"
        ):
            raise ValueError("Inconsistent conditional rotation or history layout")

    pilot_kicks = bool(report.get("pilot_kicks"))
    if pilot_kicks:
        with np.load(folder / "initial.npz", allow_pickle=False) as f:
            response = f["template"]
            if (
                response.shape
                != ((7, 6, 4, 2509) if report.get("linear_response") else (6, 4, 2509))
                or not np.isfinite(response).all()
                or sha256(np.ascontiguousarray(response).tobytes()).hexdigest()
                != report["pilot_response_sha256"]
            ):
                raise ValueError("Invalid fixed pilot spectral response")
        names_on_disk = sorted(folder.glob("columns_*.npz"))
        columns, pilot_rows = [], []
        for path in names_on_disk:
            with np.load(path, allow_pickle=False) as f:
                columns.append(f["jac"])
                if report.get("linear_response"):
                    pilot_rows.append(f["rows"])
        reference = np.concatenate(columns, axis=1)
        if reference.shape[1] != report["response_points"]:
            raise ValueError("Incomplete derivative pilot")
        if report.get("linear_response"):
            from .response_basis import verify

            verify(np.concatenate(pilot_rows), reference, response, report["linear_response"])
        else:
            np.testing.assert_allclose(reference.mean(1), response, rtol=5.0e-13, atol=1.0e-11)

    def blocks():
        for i in range(report["blocks"]):
            with np.load(folder / f"block_{i:04d}.npz", allow_pickle=False) as f:
                data = dict(f)
                if data["z"].shape != (report["block"], report["chains"], len(names)):
                    raise ValueError("Unexpected scan length")
                m = report.get("inner_steps", 1)
                interior = origin is not None and not (pilot_kicks or live_rotation)
                calls = report["steps"] * m + int(interior)
                shape = (report["block"], calls, report["chains"], 4, 2509)
                if (
                    data["position"].shape[1] != calls
                    or data["force"].shape != data["position"].shape
                ):
                    raise ValueError("Unexpected number of physical calls")
                if foreground or report.get("spectra") == "first orbit per block":
                    with np.load(folder / f"sky_{i:04d}.npz", allow_pickle=False) as sky:
                        expected = (calls + int(foreground), *shape[2:])
                        if sky["c"].shape != expected or not np.isfinite(sky["c"]).all():
                            raise ValueError("Missing first-orbit spectra")
                        if m > 1:
                            fields = sky["c"][: calls - 1].reshape(report["steps"], m, *shape[2:])
                            np.testing.assert_array_equal(
                                fields, np.broadcast_to(fields[:, :1], fields.shape)
                            )
                        for k in ("trial", "parts"):
                            np.testing.assert_array_equal(sky[k][:calls], data[k][0])
                        if foreground:
                            check_sky(folder, i, data, sky, report)
                elif data["c"].shape != shape:
                    raise ValueError("Expected spectra at every actual drift")
                if not all(np.isfinite(x).all() for x in data.values()):
                    raise ArithmeticError("Invalid saved trajectory")
                if data["accepted"].sum() != report["series"][i]["accept"]:
                    raise ValueError("Recorded acceptance count differs from the scan")
                yield data

    warm_frame = None
    if report.get("frame_rounds") or report.get("warm_frame"):
        from .active_frame import check as check_frame

        warm_frame = check_frame(folder, report, report["completed"] // 4)
    with np.load(folder / "initial.npz", allow_pickle=False) as f:
        result = trace(
            dict(f),
            blocks(),
            report["dt"],
            report["seed"],
            physical,
            origin=origin,
            foreground=foreground,
            kick_scale=report.get("kick_scale"),
            inner_steps=report.get("inner_steps", 1),
            separate_foreground=report.get("separate_foreground", False),
            tau_kick=report.get("tau_kick", False),
            pilot_kicks=pilot_kicks,
            live_rotation=live_rotation,
            warm_frame=warm_frame,
        )
    with (
        np.load(folder / "checkpoint.npz", allow_pickle=False) as ckpt,
        np.load(folder / f"block_{report['blocks'] - 1:04d}.npz", allow_pickle=False) as last,
    ):
        np.testing.assert_equal(int(ckpt["block"]), report["blocks"] - 1)
        key = jax.random.PRNGKey(report["seed"])
        for _ in range(report["completed"]):
            key = jax.random.split(key, 3)[0]
        np.testing.assert_array_equal(ckpt["key"], key)
        if foreground:
            if int(ckpt["iteration"]) != report["completed"]:
                raise ValueError("Mismatched foreground random stream")
            with np.load(
                folder / f"carry_{report['blocks'] - 1:04d}.npz", allow_pickle=False
            ) as carry:
                np.testing.assert_array_equal(ckpt["retained_c"], carry["retained_c"])
                if origin is None or live_rotation:
                    np.testing.assert_array_equal(
                        ckpt["retained_columns"], carry["retained_columns"]
                    )
        if (
            sha256(np.ascontiguousarray(ckpt["force"]).tobytes()).hexdigest()
            != result["final_force_sha256"]
        ):
            raise ValueError("Checkpoint force does not match the last accepted state")
        for target, field in (("z", "z"), ("value", "logp"), ("parts", "retained")):
            np.testing.assert_array_equal(ckpt[target], last[field][-1])
    clocks = report["series"]
    t = np.array([a["first_s"] for a in clocks])
    first, last = clocks[0]["start"], clocks[-1]["end"]
    peak = samples[(samples[:, 0] >= first) & (samples[:, 0] <= last), 1]
    result.update(
        block_times_s=t.tolist(),
        block_transitions=report["block"],
        chains=report["chains"],
        per_round_s=float(np.median(t[1:]) / report["block"]) if len(t) > 1 else None,
        batch_drifts=report["completed"] * report["steps"] * report.get("inner_steps", 1),
        jax_peak_so_far_MiB=(
            max(a["peak_bytes"] for a in clocks) / 2**20
            if all(a["peak_bytes"] is not None for a in clocks)
            else None
        ),
        scan_board_sample_MiB=float(peak.max()) if len(peak) else None,
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("telemetry", type=Path)
    parser.add_argument("output", type=Path)
    a = parser.parse_args()
    if jax.default_backend() != "cpu" or not jax.config.x64_enabled:
        raise RuntimeError("Use an independent x64 CPU process")
    result = audit(a.folder, telemetry(a.telemetry))
    a.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(result)
