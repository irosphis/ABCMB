"""Create timing, convergence and constraint tables from audited HMC analyses.

The command also runs in the standalone results archive, without JAX or Planck
data. Each run directory contains the results of modax_pe.stream_analysis and
the archived CPU rescoring report. No CLs are recomputed here.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


LABELS = {
    "two": "Two physical gradients",
    "one": "One physical gradient",
    "nested": "One gradient, four kicks",
    "optimized": "Four kicks, optimized ODE",
    "fast": "Early response + lensing sweep",
    "core": "Nine active coordinates",
    "livepool": "Live kick, multiple try",
    "optical": "One ODE tangent",
    "response": "Fixed pilot response",
    "bank": "Reused pilot response",
    "linear": "Affine pilot response",
    "population": "32 chains, moving grid",
    "pool": "32 chains, multiple try",
    "warp": "64 chains, one mode per warp",
    "primary": "32 chains, quintic primary",
    "quadrature": "32 chains, rescaled FP64",
    "storage": "32 chains, FP32 tables",
    "dss": "32 chains, DSS trial",
    "sss": "32 chains, SSS trial",
    "pooled": "SSS trial, multiple try",
    "offset": "SSS, batched lensing",
    "opacity": "SSS, opacity cells",
    "combined": "SSS, CPU batches + time panels",
    "frame": "SSS, fitted active frame",
    "direct": "FP64 Verlet",
}
UNITS = {
    "omega_b": (1, r"$\omega_{\rm b}$"),
    "omega_c": (1, r"$\omega_{\rm c}$"),
    "h": (100, r"$H_0$"),
    "tau": (1, r"$\tau$"),
    "ln1e10As": (1, r"$\ln(10^{10} A_s)$"),
    "ns": (1, r"$n_s$"),
}


def read(path):
    return json.loads(path.read_text())


def prefixes(folder, key, x, stats, summary):
    """Fixed burn-in and fixed block boundaries. Never select a convenient chain length."""
    from diagnostics import stats as ranks

    timer = read(folder / "timing.json")
    block = timer["block"]
    ends = np.array(timer["end_s"])
    burn = summary["discard"]
    if (
        block < 1
        or block % 4
        or burn % block
        or block * len(ends) != burn + len(x)
        or not np.isfinite(ends).all()
        or ends[0] <= 0
        or np.any(np.diff(ends) <= 0)
        or ends[-1] > timer["wall_s"]
        or timer["wall_s"] != summary["wall_s"]
    ):
        raise ValueError("Broken block time series")
    rows = []
    for n in range(64, len(x) + 1, block):
        elapsed = float(ends[(burn + n) // block - 1])
        measures = np.array([ranks(v) for v in np.moveaxis(x[:n], 2, 0)])
        if measures.shape != (27, 3) or not np.isfinite(measures).all():
            raise ArithmeticError("Nonfinite split-chain diagnostics")
        rh, eb, et = measures.T
        ready = bool(rh.max() <= 1.01 and min(eb.min(), et.min()) >= 400)
        rows.append(
            dict(
                run=key,
                rounds=burn + n,
                kept_per_chain=n,
                seconds=elapsed,
                max_rhat=rh.max(),
                min_bulk=eb.min(),
                min_tail=et.min(),
                worst_rhat=stats["names"][rh.argmax()],
                worst_bulk=stats["names"][eb.argmin()],
                worst_tail=stats["names"][et.argmin()],
                passes_mixing=ready,
            )
        )
    tail = rows[-1]
    np.testing.assert_allclose(
        [tail[k] for k in ("max_rhat", "min_bulk", "min_tail")],
        [summary[k] for k in ("max_rhat", "min_ess_bulk", "min_ess_tail")],
        rtol=1e-11,
    )
    # The first passing block may be transient. Require the cuts through the final block.
    stable = True
    for row in reversed(rows):
        stable &= row["passes_mixing"]
        row["passes_through_end"] = stable
    for label, field in [
        ("first", "passes_mixing"),
        ("sustained", "passes_through_end"),
    ]:
        first = next((r for r in rows if r[field]), {})
        summary[label + "_mixing_s"] = first.get("seconds")
        summary[label + "_mixing_round"] = first.get("rounds")
    return rows


def mobility(x, control, report):
    """Per-coordinate squared motion in a common CLASS metric, including rejections.

    Classify cosmic and joint motion separately because the final nuisance
    kernel can move even when the expensive cosmological proposal fails.
    A pair of independent reference draws would score two in expectation.
    This is a short-lag diagnostic and does not replace tail or bulk ESS.
    """
    names = control["names"]
    sigma = np.array([control["parameters"][k]["sd"] for k in names])
    corr = np.asarray(control["correlation"])
    if corr.shape != (len(names), len(names)) or not np.all(sigma > 0):
        raise ValueError("Missing CLASS covariance")
    dx = np.diff(x, axis=0) / sigma
    chains = dx.shape[1]
    out = {}
    for label, n in [("cosmology", 6), ("joint", len(names))]:
        lower = np.linalg.cholesky(corr[:n, :n])
        z = np.linalg.solve(lower, dx[..., :n].reshape(-1, n).T)
        jumps = np.mean(z**2, axis=0).reshape(-1, chains)
        by_chain = np.mean(jumps, axis=0)
        out[label] = dict(
            esjd_per_dimension=by_chain.mean(),
            by_chain=by_chain.tolist(),
            all_retained_pairs=jumps.size,
            fraction_moved=float(np.mean(jumps > 0)),
            warm_esjd_per_s=by_chain.mean() * report["proposals_per_s"],
            retained_esjd_per_wall_s=jumps.sum() / report["wall_s"],
            retained_esjd_per_s_charging_pilot=jumps.sum()
            / (report["wall_s"] + report["pilot_derivative_first_s"]),
        )
    return out


def live_coordinates(directory, reports):
    """Audit independently fitted metrics with matched physical starts and noise."""
    from hashlib import sha256

    fields = ("root", "origin", "x", "shift", "scale", "pilot_mean", "pilot_root", "eigen")
    inputs = []
    for name in ("core", "livepool"):
        with np.load(directory / name / "metric.npz", allow_pickle=False) as f:
            m = {key: np.asarray(f[key]) for key in fields}
        n = reports[name]["chains"]
        shape = (n, 27)
        if m["root"].shape != (27, 27) or m["pilot_root"].shape != (27, 27):
            raise ValueError("Invalid metric shape")
        if any(m[key].shape != shape for key in ("x", "shift", "origin")):
            raise ValueError("Invalid initial positions")
        if any(m[k].shape != (27,) for k in ("scale", "pilot_mean", "eigen")):
            raise ValueError("Invalid pilot statistics")
        if not all(np.isfinite(x).all() for x in m.values()):
            raise ValueError("Nonfinite pilot inputs")
        for key, field in (("root", "metric_sha256"), ("origin", "origin_sha256")):
            digest = sha256(np.ascontiguousarray(m[key]).tobytes()).hexdigest()
            if digest != reports[name][field]:
                raise ValueError("The actual live metric differs from its own recorded digest")
        mean = m["shift"] + m["origin"] @ m["root"].T
        if not np.allclose(mean, m["pilot_mean"], rtol=0, atol=1e-11):
            raise ValueError("The fitted origin must reconstruct the pilot mean")
        inputs.append(m)

    a, b = inputs
    for key in fields[2:]:
        if not np.array_equal(a[key], b[key]):
            raise ValueError(f"Different live starting inputs at {key}")
    ra, rb = a["root"], b["root"]
    ca, cb = ra @ ra.T, rb @ rb.T
    return dict(
        same_pilot_inputs=True,
        same_root=bool(np.array_equal(ra, rb)),
        same_origin=bool(np.array_equal(a["origin"], b["origin"])),
        relative_root_frobenius=float(np.linalg.norm(rb - ra) / np.linalg.norm(ra)),
        relative_covariance_frobenius=float(np.linalg.norm(cb - ca) / np.linalg.norm(ca)),
        coordinate_operator_norm=float(np.linalg.norm(np.linalg.solve(ra, rb) - np.eye(27), ord=2)),
        max_origin_change=float(np.max(np.abs(a["origin"] - b["origin"]))),
    )


def matched_runs(reports):
    """Pair only runs verified against the same keys, momenta and starts in main."""
    for first, second in [
        ("optimized", "fast"),
        ("core", "livepool"),
        ("bank", "linear"),
        ("population", "pool"),
        ("pool", "primary"),
        ("population", "quadrature"),
        ("quadrature", "storage"),
        ("population", "storage"),
        ("population", "dss"),
        ("population", "sss"),
        ("storage", "dss"),
        ("storage", "sss"),
        ("dss", "sss"),
        ("sss", "pooled"),
        ("pool", "pooled"),
        ("pooled", "offset"),
        ("primary", "offset"),
        ("offset", "opacity"),
        ("opacity", "combined"),
        ("offset", "combined"),
        ("combined", "frame"),
        ("offset", "frame"),
    ]:
        if first not in reports or second not in reports:
            continue
        a, b = reports[first], reports[second]
        if (a["seed"], a["chains"], a["rounds"]) != (
            b["seed"],
            b["chains"],
            b["rounds"],
        ):
            raise ValueError("Unmatched run shapes or seeds")
        yield first, second


def paired_changes(directory, reports):
    """Use chain-level differences, preserving within-chain time dependence."""
    for first, second in matched_runs(reports):
        if not all(reports[k]["passes_cuts"] for k in (first, second)):
            continue
        pair = []
        for name in (first, second):
            with np.load(directory / name / "direct.npz", allow_pickle=False) as data:
                x = data["x"]
                labels = data["names"].tolist()
            with np.load(directory / name / "transitions.npz", allow_pickle=False) as data:
                pair.append((x, labels, data["accepted"], data["fg_accept"]))
        (x, labels, p, u), (y, other, q, v) = pair
        if labels != other or x.shape != y.shape or p.shape != q.shape:
            raise ValueError("Paired chains have different parameter orders or lengths")
        # Compute differences before averaging. The FP32 and FP64 versions
        # can agree very closely over long stretches of each chain.
        differences = (y - x).mean(axis=0)
        change = differences.mean(axis=0)
        err = differences.std(axis=0, ddof=1) / np.sqrt(len(differences))
        spread = x.std(axis=(0, 1), ddof=1)
        if np.any(spread <= 0):
            raise ValueError("Unidentified scale in the paired control")
        for i, key in enumerate(labels):
            scale = 100.0 if key == "h" else 1.0
            yield dict(
                first=first,
                second=second,
                parameter="H0" if key == "h" else key,
                matching_ids=len(differences),
                retained_per_chain=len(x),
                delta_mean=change[i] * scale,
                chain_se=err[i] * scale,
                control_sd=spread[i] * scale,
                delta_sd=change[i] / spread[i],
                chain_se_sd=err[i] / spread[i],
                attempts=p.size,
                decisions_changed=int(np.count_nonzero(p != q)),
                foreground_changed=int(np.count_nonzero(u != v)),
            )


def paired_motion(reports):
    """Contrast matched chain IDs, conditional on the prepared inputs and measured times."""
    rows = []
    for first, second in matched_runs(reports):
        a, b = reports[first], reports[second]
        for family in ("cosmology", "joint"):
            l, r = [np.array(k["mobility"][family]["by_chain"]) for k in (a, b)]
            for metric, u, v in [
                ("per_dimension", l, r),
                ("per_warm_second", l * a["proposals_per_s"], r * b["proposals_per_s"]),
            ]:
                diff = v - u
                rows.append(
                    dict(
                        first=first,
                        second=second,
                        family=family,
                        metric=metric,
                        matching_ids=len(diff),
                        first_mean=u.mean(),
                        second_mean=v.mean(),
                        change=diff.mean(),
                        paired_chain_se=diff.std(ddof=1) / np.sqrt(len(diff)),
                        second_larger_count=int(np.sum(diff > 0)),
                    )
                )
    return rows


def transitions(folder, report, replay):
    """Count every proposal, even rejected ones, and bind common-random-number controls."""
    timing = read(folder / "timing.json")
    check_block_timing(timing, report)
    with np.load(folder / "transitions.npz", allow_pickle=False) as data:
        delta, prob, take, fg = [data[k] for k in ("delta", "prob", "accepted", "fg_accept")]
    shape = (report["rounds"], report["chains"])
    if (
        any(a.shape != shape for a in (delta, prob, take, fg))
        or not np.isfinite(delta).all()
        or take.dtype.kind != "b"
        or fg.dtype.kind != "b"
        or take.sum() != replay["acceptances"]
        or fg.sum() != replay["foreground"]["acceptances"]
    ):
        raise ValueError("Missing proposal or inconsistent decision counts")
    np.testing.assert_allclose(prob, np.exp(np.minimum(delta, 0.0)), rtol=1e-10, atol=5e-10)
    np.testing.assert_allclose(np.abs(delta).max(), replay["maximum_abs_log_ratio"], rtol=1e-9)
    peak = np.asarray(timing["device_peak_bytes"], np.int64)
    live = np.asarray(timing["device_live_bytes"], np.int64)
    if (
        peak.shape != live.shape
        or peak.shape != (len(timing["end_s"]),)
        or not len(peak)
        or np.any(live <= 0)
        or np.any(peak < live)
    ):
        raise ValueError("Invalid allocator telemetry")
    report.update(
        allocator_peak_MiB=float(peak.max() / 2**20),
        allocator_end_MiB=float(live[-1] / 2**20),
        noise_sha256=timing["noise_sha256"],
        origin_sha256=timing.get("origin_sha256"),
        metric_sha256=timing.get("metric_sha256"),
        log_ratio_rms=float(np.sqrt(np.mean(delta**2))),
        log_ratio_abs_p50=float(np.quantile(np.abs(delta), 0.5)),
        log_ratio_abs_p99=float(np.quantile(np.abs(delta), 0.99)),
        log_ratio_abs_max=float(np.abs(delta).max()),
        mean_probability=float(prob.mean()),
    )


def device_activity(trace, intervals, discard, block):
    """Sample the board in retained block windows, excluding gaps and setup."""
    if (
        trace.ndim != 2
        or trace.shape[1] != 5
        or intervals.ndim != 2
        or intervals.shape[1] != 2
        or block < 1
        or discard % block
        or not 0 <= discard // block < len(intervals)
        or not np.all(np.isfinite(trace))
        or not np.all(np.isfinite(intervals))
        or np.any(np.diff(trace[:, 0]) <= 0)
        or np.any(np.diff(intervals, axis=1) <= 0)
        or np.any(intervals[1:, 0] < intervals[:-1, 1])
        or np.any((trace[:, 2] < 0) | (trace[:, 2] > 100))
    ):
        raise ValueError("Malformed sampled device history")
    left, right = np.searchsorted(trace[:, 0], intervals[discard // block :]).T
    if np.any(right <= left):
        raise ValueError("Missing GPU samples in a retained block")
    live = np.concatenate([trace[i:j] for i, j in zip(left, right, strict=True)])
    return dict(
        board_samples=len(live),
        board_busy_percent=float(np.mean(live[:, 2])),
        board_sm_mhz=float(np.mean(live[:, 3])),
        board_retained_peak_mib=float(np.max(live[:, 1])),
    )


def image_build_charge(result, key):
    """Include a one-time cold build for the two jobs which restored a private cache."""
    record = result.get("offline_images")
    if key not in ("combined", "frame"):
        if record is not None:
            raise ValueError("Unexpected external compile time")
        return 0.0
    if not record or record["verified_slots"] != [1, 2, 3]:
        raise ValueError("Missing device-side cache record")
    a, b = record["cold"], record["reused"]
    if (
        a["kernel"] != b["kernel"]
        or a["target"] != b["target"]
        or a["target"] != [7, 5]
        or a["precision"] != b["precision"]
        or a["precision"] != "single"
        or b["variant"] != "endpoint-sss"
        or [q["phase"] for q in a["images"]] != [0, 2, 3]
        or len(b["images"]) != 3
    ):
        raise ValueError("Wrong solver cache")
    for first, reused in zip(a["images"], b["images"], strict=True):
        if (
            first["phase"] != reused["phase"]
            or first["cache_misses"] != 1
            or reused["cache_hits"] != 1
            or first["cubin_sha256"] != reused["sha256"]
            or not 0 < first["elapsed_s"] < np.inf
        ):
            raise ValueError("Different or invalid prebuilt image")
    return sum(q["elapsed_s"] for q in a["images"])


def audit(folder, control, key):
    result = read(folder / "result.json")
    stats = read(folder / "direct.json")
    perf = read(folder / "performance.json")
    replay = read(folder / "decisions.json")
    check = read(folder / "reverse.json")
    cpu = read(folder / "same-sky.json")
    contrast = read(folder / "class-contrast.json")
    with np.load(folder / "direct.npz", allow_pickle=False) as data:
        x = data["x"]
        if data["names"].tolist() != stats["names"] or not np.isfinite(x).all():
            raise ValueError("Incorrect parameter names or nonfinite physical states")
    kept = stats["kept_per_chain"]
    chains = stats["run"]["chains"]
    proposals = stats["run"]["rounds"] * chains
    trial = {
        "dss": "dss",
        "sss": "sss",
        "pooled": "sss",
        "offset": "sss",
        "opacity": "sss",
        "combined": "sss",
        "frame": "sss",
    }.get(key)
    if (
        stats["run"]["ode_precision"] != (trial or "double")
        or any(
            source.get("multiple_try", False)
            != (
                key
                in (
                    "pool",
                    "pooled",
                    "warp",
                    "primary",
                    "livepool",
                    "offset",
                    "opacity",
                    "combined",
                    "frame",
                )
            )
            for source in (stats["run"], result, perf)
        )
        or result.get("phase_precision") != trial
        or perf.get("phase_precision") != trial
    ):
        raise ValueError("Incorrect ODE precision")
    if trial and (
        perf.get("precision_by_system")
        != dict(zip(("pre_fluid", "fluid", "streaming"), trial, strict=True))
        or stats["run"]["source"]
        != "ABCMB-split-common-grid-table32-"
        + trial
        + {
            "offset": "-quintic",
            "opacity": "-quintic-opacity",
            "combined": "-quintic-opacity-lu-batched-source32-time224",
            "frame": "-quintic-opacity-lu-batched-source32-time224",
        }.get(key, "")
        or (perf.get("double_build") is not None) != ("d" in trial)
        or perf.get("endpoint") != "modax Rodas5P " + trial.upper()
        or not perf.get("external_ode")
    ):
        raise ValueError("Inconsistent phase trial")
    if (
        stats["names"] != control["names"]
        or stats["names"][:6] != list(UNITS)
        or x.shape != (kept, chains, 27)
        or stats["run"]["seed"] != result["seed"]
        or not stats["run"]["original_lowE"]
        or stats["run"]["diagnostic_precision"] != bool(trial)
        or replay["decisions"] != proposals
        or replay["foreground"]["decisions"] != proposals
        or replay["acceptances"] != result["primary_accepted"]
        or result["reverse"] != check
        or result["joint"] != stats["joint"]
        or cpu["count"] != result["cobaya_same_sky_rows"]
        or cpu["count"] == 0
        or max(max(v["max_abs"]) for v in cpu["files"].values()) >= 1e-8
    ):
        raise ValueError(f"Inconsistent physical run or independent checks in {folder}")
    for i, k in enumerate(stats["names"]):
        v = stats["parameters"][k]
        np.testing.assert_allclose(
            [x[..., i].mean(), x[..., i].std(ddof=1)],
            [v["mean"], v["sd"]],
            rtol=2e-12,
            atol=2e-13,
        )
        if i < 6:
            other = control["parameters"][k]
            pooled = np.hypot(v["mcse"], other["mcse"])
            np.testing.assert_allclose(
                (v["mean"] - other["mean"]) / pooled,
                contrast["parameters"][k]["mcse_units"],
                rtol=1e-9,
                atol=2e-9,
            )
    time = perf["session_wall_s"]
    warm = perf["per_round_s"]
    joint = stats["joint"]
    passed = (
        joint["max_rhat"] <= 1.01
        and min(joint["min_ess_bulk"], joint["min_ess_tail"]) >= 400
        and check["lowE_mismatches"] == 0
    )
    if passed != result["diagnostic_criteria_met"]:
        raise ValueError(f"Review the diagnostic status in {folder}")
    forward = perf["physical_gradients_per_proposal"]
    partial = perf.get("partial_gradients_per_proposal", 0)
    extra = perf["value_only_endpoints_per_proposal"]
    if perf["forward_orbit_solutions"] != proposals * (forward + partial + extra):
        raise ValueError(f"Unexpected number of physical solves in {folder}")
    # Attribute total rates using the sum of synchronized production intervals.
    # A rounded median warm time cannot reconstruct total active time.
    active = perf["active_blocks_s"]
    if not 0 < active <= time or not 0 < kept <= proposals // chains:
        raise ValueError("Invalid sampling times or retained chain length")
    prepared = perf.get("pilot_bank") or {}
    incremental = prepared.get("original_joint_s", 0.0)
    offline = image_build_charge(result, key)
    first_use = time + incremental + offline
    activity = dict.fromkeys(
        ("board_samples", "board_busy_percent", "board_sm_mhz", "board_retained_peak_mib")
    )
    if (folder / "device.npz").exists():
        timing = read(folder / "timing.json")
        with np.load(folder / "device.npz", allow_pickle=False) as device:
            intervals = device["intervals"]
            np.testing.assert_allclose(
                intervals[:, 1] - intervals[0, 1],
                np.asarray(timing["end_s"]) - timing["end_s"][0],
                atol=1e-6,
                rtol=0,
            )
            activity = device_activity(
                device["trace"], intervals, stats["run"]["rounds"] - kept, timing["block"]
            )
    if prepared and not (incremental > 0 and prepared.get("replayed")):
        raise ValueError("Missing bank provenance or inconsistent pilot re-evaluation")
    spline = perf.get("primary_spline")
    if bool(spline) != (
        key in ("primary", "offset", "opacity", "combined", "frame")
    ) or spline != stats["run"].get("primary_spline"):
        raise ValueError("Missing or inconsistent sparse primary interpolation")
    if spline:
        import hashlib

        spline_path = folder / "primary-spline.npz"
        if not spline_path.exists():
            # Identical matrices are stored once in a multi-run archive.
            spline_path = folder.parent / spline_path.name
        with np.load(spline_path, allow_pickle=False) as f:
            for field, array in (
                ("matrix", np.asarray(f["weights"])),
                ("nodes", f["nodes"].astype("<i8")),
                ("ell", f["ell"].astype("<i8")),
            ):
                if (
                    hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()
                    != spline[field + "_sha256"]
                ):
                    raise ValueError("Changed pre-lensing interpolation array")
        if not (
            spline["name"] in ("quintic", "weighted")
            and spline["degree"] == 5
            and stats["run"]["source"]
            == (
                "ABCMB-split-common-grid-table32-sss-"
                if key in ("offset", "opacity", "combined", "frame")
                else "ABCMB-split-"
            )
            + spline["name"]
            + ("-opacity" if key in ("opacity", "combined", "frame") else "")
            + ("-lu-batched-source32-time224" if key in ("combined", "frame") else "")
            and (spline["knots"], spline["outputs"], spline["last_knot"]) == (130, 3761, 3770)
        ):
            raise ValueError("Unexpected primary grid or variable")
    thermal = (
        dict(expansion="native", saha="panels", opacity="gauss", order=4, rsa="first-hit")
        if key in ("opacity", "combined", "frame")
        else None
    )
    if key in ("combined", "frame"):
        thermal.update(chord="inline-pivoted-lu", output="parallel-hermite", rows_per_worker=8)
    projected = key in ("combined", "frame")
    products = "separate32" if projected else None
    time_projection = (perf.get("common_grid") or {}).get("time_projection")
    if projected:
        expected_basis = dict(
            rule="legendre224",
            first_wave=384,
            columns=224,
            full=499,
            basis_sha256="c1a03744d64b6883d9e3ba014a4797a9dcae8f500bbcb90c01bfe7406a0aa260",
        )
        grid = perf["common_grid"]
        # The common distance grid is generated through the selected thermal producer.
        if (
            grid.get("fiducial") != [0.02237, 0.12, 0.674, 0.0544, 3.044522437723423, 0.9649]
            or grid["reference_sha256"] != "01bce1d73d023f47c13c8600edbf10d846f2f74dfd602b670c11e499d1d7be3c"
        ):
            raise ValueError("Unknown batched reference geometry")
        if time_projection != expected_basis or perf["common_grid"].get("table_bytes") != 977873664:
            raise ValueError("Invalid projected optical basis or retained size")
    if projected != bool(time_projection) or any(
        part.get("time_projection") != time_projection for part in (stats["run"], perf)
    ):
        raise ValueError("Conflicting time projection records")
    if any(
        part.get("source_products") != products
        for part in (stats["run"], perf, perf.get("common_grid") or {})
    ):
        raise ValueError("Unexpected transfer-source product arithmetic")
    if any(
        part.get("endpoint_thermal") != thermal
        for part in (stats["run"], perf, perf.get("common_grid") or {})
    ):
        raise ValueError("Changed thermal setting for physical endpoints")
    if key in ("offset", "opacity", "combined", "frame"):
        grid = perf["common_grid"]
        if (
            grid.get("primary_matrix_sha256") != spline["matrix_sha256"]
            or grid.get("primary_spline") != "quintic"
            or grid["method"] not in ("offset", "offset-batch")
            or perf["endpoint_sky"] != "ordered-" + grid["method"]
        ):
            raise ValueError("Inconsistent rescaled quintic target")
    frame = perf.get("warm_frame")
    if (
        bool(frame) != (key == "frame")
        or frame != stats["run"].get("warm_frame")
        or (
            frame
            and not (
                frame["rounds"] == 64 <= stats["discarded_per_chain"]
                and frame["chains"] == chains
                and len(frame["centered_sha256"]) == 64
            )
        )
    ):
        raise ValueError("Missing or inconsistent frozen active metric")
    if frame:
        factor = np.array(frame["factor"])
        if (
            factor.shape != (9, 9)
            or np.any(np.triu(factor, 1))
            or not np.all(np.diag(factor) > 0)
            or not np.isfinite(frame["center"]).all()
        ):
            raise ValueError("Invalid 9-dimensional Cholesky factor")
        np.testing.assert_allclose(
            factor @ np.asarray(frame["inverse"]), np.eye(9), atol=1e-11, rtol=0
        )
    cost = perf.get("production_host") or {}
    host = [cost[k] for k in ("endpoint", "force") if cost.get(k)]
    visible = sum(h["visible_s"] for h in host)
    production = sum(h["producer_s"] for h in host)
    queued = sum(h["queued_wait_s"] for h in host)
    memory = folder / "host-build.json"
    releases = []
    if memory.exists():
        build = read(memory)
        releases = build["releases"]
        if (
            [r["stage"] for r in releases] != ["metric pilot", "standalone force and score"]
            or build["scan"] != perf["scan_build"]
            or any(r["elapsed_s"] <= 0 for r in releases)
        ):
            raise ValueError("Incomplete live compiler record")
    host_peak = perf["scan_build"].get("host_KiB", {}).get("VmHWM")
    if host_peak is not None and not releases:
        raise ValueError("Missing worker lifetime record")
    report = dict(
        seed=result["seed"],
        code=result["code"],
        endpoint=perf.get("endpoint_sky", "native"),
        pilot_prepared_separately=perf.get("pilot_bank") is not None,
        external_ode=perf.get("external_ode", False),
        shared_seed_with_response_control=key in ("bank", "linear"),
        shared_seed_with_ode_control=key in ("optimized", "fast"),
        shared_seed_with_quadrature_control=key
        in (
            "population",
            "quadrature",
            "storage",
            "dss",
            "sss",
            "pool",
            "pooled",
            "primary",
            "offset",
            "opacity",
            "combined",
            "frame",
        ),
        multiple_try=key
        in (
            "pool",
            "pooled",
            "warp",
            "primary",
            "livepool",
            "offset",
            "opacity",
            "combined",
            "frame",
        ),
        ode_precision=trial or "double",
        warm_frame_rounds=frame.get("rounds", 0) if frame else 0,
        thermal_history={
            "frame": "panel-opacity-lu-batched",
            "combined": "panel-opacity-lu-batched",
            "opacity": "panel-opacity",
        }.get(key, "native"),
        diagnostic_precision=bool(trial),
        alternate_target=bool(perf.get("common_grid") or spline),
        primary_interpolation=spline["name"] if spline else "cubic",
        source_products=products,
        time_columns=(time_projection or {}).get("columns"),
        table_dtype=(perf.get("common_grid") or {}).get("storage"),
        table_bytes=(perf.get("common_grid") or {}).get("table_bytes"),
        table_build=(perf.get("common_grid") or {}).get("build_storage"),
        largest_master_tile_bytes=(perf.get("common_grid") or {}).get("largest_master_tile_bytes"),
        grid_hash=(perf.get("common_grid") or {}).get("reference_sha256"),
        radial_grid="rescaled" if perf.get("common_grid") else "moving",
        moving_fallback=(perf.get("radial_coverage") or {}).get("moving_fallback"),
        round_test_seconds=(perf.get("round_comparison") or {}).get("end", 0.0)
        - (perf.get("round_comparison") or {}).get("start", 0.0),
        time_sweep=perf.get("sweep_limber", False),
        ceiling_scope=perf.get("ceiling_scope"),
        variable_response=perf.get("linear_response") is not None,
        endpoint_batches=perf.get("value_groups", 1),
        pipeline_rounds=perf.get("pipeline_rounds", False),
        pipeline_blocks=perf.get("pipeline_blocks"),
        host_calls=((perf.get("production_host") or {}).get("endpoint") or {}).get("calls"),
        queued_endpoints=((perf.get("production_host") or {}).get("endpoint") or {}).get("queued"),
        cross_round_endpoints=(
            ((perf.get("production_host") or {}).get("endpoint") or {}).get("crossing")
            if perf.get("pipeline_rounds")
            else 0
        ),
        pilot_derivative_first_s=incremental,
        offline_build_s=offline,
        **activity,
        first_use_s=first_use,
        min_bulk_ess_per_s_first_use=joint["min_ess_bulk"] / first_use,
        min_tail_ess_per_s_first_use=joint["min_ess_tail"] / first_use,
        response_bank_hash=prepared.get("sha256"),
        initial_joint_s=perf["initial_joint_s"],
        merged_saves=perf["merged_saves"],
        passive_tau=perf.get("passive_tau", False),
        endpoint_group_size=perf.get("value_group_size", chains),
        active_blocks_s=active,
        active_transitions_per_s=proposals / active,
        active_wall_fraction=active / time,
        burn_retention=kept * chains / proposals,
        min_bulk_ess_per_retained=joint["min_ess_bulk"] / (kept * chains),
        min_tail_ess_per_retained=joint["min_ess_tail"] / (kept * chains),
        min_bulk_ess_per_s_charging_pilot=joint["min_ess_bulk"] / (time + incremental),
        min_tail_ess_per_s_charging_pilot=joint["min_ess_tail"] / (time + incremental),
        visible_host_s=visible if perf.get("production_host") else None,
        producer_total_s=production if host else None,
        queued_wait_s=queued if host else None,
        visible_host_fraction=visible / active if host else None,
        compiler_release_s=sum(r["elapsed_s"] for r in releases) if releases else None,
        host_through_compile_peak_MiB=host_peak / 1024 if host_peak else None,
        stage_target_s=perf.get("target"),
        stage_force_s=perf.get("force"),
        chains=chains,
        rounds=proposals // chains,
        discard=stats["discarded_per_chain"],
        retained=kept * chains,
        hmc_coordinates=perf.get("hmc_coordinates", 27),
        gradients_per_proposal=forward,
        partial_gradients_per_proposal=partial,
        pilot_kicks=perf.get("pilot_kicks", False),
        kick_ode_directions=perf.get("kick_ode_directions", 4),
        value_only_per_proposal=extra,
        score_kicks_per_proposal=perf["score_kicks_per_proposal"],
        dt=result["dt"],
        warm_round_s=warm,
        proposals_per_s=chains / warm,
        acceptance=replay["acceptances"] / proposals,
        conditional_acceptance=replay["foreground"]["acceptances"] / proposals,
        changed_without_lowE=replay["changed_without_lowE"],
        first_block_s=perf["through_first_block_s"],
        scan_compile_s=perf["scan_build"]["compile_s"],
        wall_s=time,
        peak_MiB=perf["session_peak_MiB"],
        **joint,
        min_joint_bulk_per_wall_s=joint["min_ess_bulk"] / time,
        min_joint_tail_per_wall_s=joint["min_ess_tail"] / time,
        min_cosmology_bulk_per_wall_s=stats["cosmology"]["min_ess_bulk"] / time,
        max_reverse_position=check["max_position"],
        max_reverse_ratio=check["max_log_ratio"],
        reverse_lowE_mismatches=check["lowE_mismatches"],
        passes_cuts=passed,
    )
    for family in ("bulk", "tail"):
        product = (
            report["active_transitions_per_s"]
            * report["active_wall_fraction"]
            * report["burn_retention"]
            * report[f"min_{family}_ess_per_retained"]
        )
        np.testing.assert_allclose(product, report[f"min_joint_{family}_per_wall_s"], rtol=1e-12)
    if report["endpoint_batches"] * report["endpoint_group_size"] != chains:
        raise ValueError("Inconsistent number of cosmologies in a production batch")
    report["mean_difference_in_pooled_mcse"] = {
        k: contrast["parameters"][k]["mcse_units"] for k in UNITS
    }
    if (folder / "split-work.json").is_file():
        report["residuals"] = read(folder / "split-work.json")["blocks"]
    transitions(folder, report, replay)
    report["mobility"] = mobility(x, control, report)
    return report, stats, prefixes(folder, key, x, stats, report)


def intervals(label, stats):
    if stats["quantile_levels"] != [0.025, 0.16, 0.5, 0.84, 0.975]:
        raise ValueError("Unsupported quantile probabilities")
    for k in stats["names"]:
        item = stats["parameters"][k]
        for name, scale in [(k, 1)] + ([("H0", 100)] if k == "h" else []):
            params = {t: scale * item[t] for t in ("mean", "sd", "mcse")}
            params.update(
                dict(
                    zip(
                        ("p025", "p16", "median", "p84", "p975"),
                        np.array(item["quantiles"]) * scale,
                        strict=True,
                    )
                )
            )
            params.update({t: item[t] for t in ("rhat", "ess_bulk", "ess_tail", "lag1")})
            yield dict(run=label, parameter=name, **params)


def controlled_means(folder, key, record, control):
    """Verify the attached mean-only estimates and compare with the independent CPU mean."""
    if __package__:
        from .momentum_control import report
    else:
        from momentum_control import report
    replay = report(folder)
    saved = read(folder / "mean-control.json")
    with (
        np.load(folder / "transitions.npz", allow_pickle=False) as t,
        np.load(folder / "mean-inputs.npz", allow_pickle=False) as m,
    ):
        for field in ("prob", "accepted", "delta"):
            np.testing.assert_array_equal(t[field][record["discard"] :], m[field])
    for name, x in replay["parameters"].items():
        ref = saved["parameters"][name]
        other = control["parameters"][name]
        for field, observed in x.items():
            previous = ref[field]
            if field == "batch_ratios":
                observed = [observed[k] for k in previous]
                previous = list(previous.values())
            np.testing.assert_allclose(observed, previous, rtol=1e-9, atol=1e-12)
        change = x["controlled_mean"] - other["mean"]
        uncertainty = np.hypot(x["controlled_chain_mcse"], other["mcse"])
        yield dict(
            run=key,
            passes_cuts=record["passes_cuts"],
            alternate_target=record["alternate_target"],
            parameter=name,
            class_mcse_units=change / uncertainty,
            **{k: v for k, v in x.items() if k not in ("batch_ratios", "ratio_interval")},
            lower=x["ratio_interval"][0],
            upper=x["ratio_interval"][1],
            **{f"batch_{size}": x["batch_ratios"].get(str(size)) for size in (16, 32, 96)},
        )


def write_table(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def check_block_timing(timing, summary):
    """Check the serial queue at block boundaries before pooling durations.

    Timed callbacks are charged on consumption. An inherited job can start
    before the synchronized block. There is no per-block ceiling in that case.
    Older standalone archives have totals only.
    """
    rows = timing.get("block_work_s")
    if rows is None:
        return
    if len(rows) != len(timing["end_s"]) or not rows:
        raise ValueError("Incomplete synchronized block record")
    work = np.asarray(rows, dtype=float)
    if work.shape != (len(rows), 3) or not np.isfinite(work).all():
        raise ValueError("Each block needs finite elapsed, producer and callback times")
    elapsed, producer, callback = work.T
    if (elapsed <= 0).any() or (work < 0).any():
        raise ValueError("Invalid block duration")
    if (callback > elapsed).any() or (
        not summary.get("pipeline_blocks") and (producer > elapsed).any()
    ):
        raise ValueError("Work exceeds its synchronized block")
    for field, column in zip(
        ("active_blocks_s", "producer_total_s", "visible_host_s"), work.T, strict=True
    ):
        expected = summary[field] if summary[field] is not None else 0.0
        if not np.isclose(column.sum(), expected, rtol=1e-10, atol=1e-8):
            raise ValueError(f"Inconsistent block total for {field}")


def resource_limits(records):
    """Bounds for a one-job thermal queue and fixed startup, not hardware limits.

    S counts completed, synchronized blocks. H is elapsed time inside the
    serial thermal producer, including work overlapped with the device.
    V measures time inside the consuming callbacks. H and V overlap.
    The records for this comparison never carry jobs across blocks.
    """
    for key, r in records.items():
        h = r["producer_total_s"]
        if h is None or r.get("pipeline_blocks"):
            continue
        s, w, p, v = (
            float(r[name])
            for name in ("active_blocks_s", "wall_s", "pilot_derivative_first_s", "visible_host_s")
        )
        offline = r.get("offline_build_s", 0.0)
        total = w + p + offline
        if not (0 < h <= s <= w and 0 <= v < s and min(p, offline) >= 0 and np.isfinite(total)):
            raise ValueError(f"Inconsistent one-worker timing for {key}")
        fixed = total - s
        yield dict(
            run=key,
            passes_cuts=r["passes_cuts"],
            synchronized_s=s,
            serial_producer_s=h,
            exposed_callback_s=v,
            unexposed_producer_lower_s=max(0.0, h - v),
            non_block_wall_s=w - s,
            separate_pilot_s=p,
            offline_build_s=offline,
            producer_fraction=h / s,
            exposed_fraction=v / s,
            active_rate_bound_fixed_host=s / h,
            wall_rate_bound_fixed_host=w / (w - s + h),
            first_use_rate_bound_fixed_host=total / (fixed + h),
            active_rate_bound_delete_callbacks=s / (s - v),
            first_use_rate_bound_delete_callbacks=total / (total - v),
            first_use_rate_bound_free_blocks=total / fixed if fixed > 0 else None,
            minimum_host_rate_factor_for_double_active=max(1.0, 2.0 * h / s),
            minimum_host_rate_factor_for_double_first_use=(
                max(1.0, h / (total / 2 - fixed)) if total / 2 > fixed else None
            ),
            min_bulk_per_attempt=r["min_ess_bulk"] / (r["rounds"] * r["chains"]),
            min_tail_per_attempt=r["min_ess_tail"] / (r["rounds"] * r["chains"]),
        )


def resource_chart(output, records):
    """Plot elapsed time partitions under the measured serial producer schedule."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    limits = {r["run"]: r for r in resource_limits(records)}
    labels = {
        "fast": "16 chains, fresh gradient",
        "core": "16 chains, nine active variables",
        "livepool": "16 chains, multiple try",
        "primary": "32 chains, moving FP64",
        "pooled": "32 chains, SSS cubic",
        "offset": "32 chains, batched quintic",
        "opacity": "32 chains, opacity cells",
        "combined": "32 chains, CPU batches + time panels",
        "frame": "32 chains, fitted active frame",
    }
    rows = [key for key in labels if key in limits]
    if not rows:
        return
    dark = "#14344A"
    muted = "#536D80"
    bg = "#F8FAFC"
    palette = ["#BCD1DE", "#237C7C", "#EAAA60"]
    n = len(rows)
    fig = plt.figure(figsize=(15, 4.2 + 0.64 * n), facecolor=bg)
    h = fig.get_figheight()

    def y(offset):
        return 1.0 - offset / h

    def note(x, dy, label, size=11, *, color=dark, weight="normal", ha="left"):
        fig.text(x, y(dy), label, color=color, fontweight=weight, fontsize=size, va="center", ha=ha)

    note(0.034, 0.39, "How much time could a faster GPU save?", 22, weight="bold")
    note(
        0.034,
        0.83,
        "Planck 2018   /   ABCMB on a Tesla T4     •     Each bar charges setup, separate pilot and offline kernel builds where applicable.",
        color=muted,
    )
    for x, c, label in zip(
        (0.035, 0.308, 0.612),
        palette,
        (
            "Setup, pilot, builds and gaps",
            "CPU thermal production during blocks",
            "Other time inside sampling blocks",
        ),
        strict=True,
    ):
        note(x, 1.27, "■", 16, color=c)
        note(x + 0.019, 1.27, label, 10.8)
    for x, label in (
        (0.035, "Execution path"),
        (0.258, "Fraction of elapsed time"),
        (0.726, "Total"),
        (0.802, "In blocks"),
        (0.896, "First use"),
    ):
        note(x, 1.88, label, 11.3, weight="bold")
    note(0.865, 1.56, "Speedup ceiling", 11.3, weight="bold", ha="center")
    for i, k in enumerate(rows):
        entry = limits[k]
        s, p, f = (
            entry[key] for key in ("synchronized_s", "serial_producer_s", "non_block_wall_s")
        )
        fixed = f + entry["separate_pilot_s"] + entry["offline_build_s"]
        total = s + fixed
        center = 2.32 + 0.64 * i
        label = labels[k] + ("" if entry["passes_cuts"] else " *")
        note(0.035, center, label, 10.9)
        ax = fig.add_axes([0.258, y(center + 0.206), 0.444, 0.412 / h])
        ax.axis("off")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        left = 0
        for j, t in enumerate((fixed, p, s - p)):
            width = t / total
            ax.barh(0.5, width, left=left, color=palette[j], height=0.88, edgecolor=bg, lw=1.2)
            if width > 0.051:
                ax.text(
                    left + width / 2,
                    0.5,
                    f"{width:.0%}",
                    ha="center",
                    va="center",
                    fontsize=9.4,
                    color="white" if j == 1 else dark,
                    fontweight="bold",
                )
            left += width
        note(0.726, center, f"{total:,.0f} s")
        for x, field in (
            (0.825, "active_rate_bound_fixed_host"),
            (0.918, "first_use_rate_bound_fixed_host"),
        ):
            note(x, center, f"{entry[field]:.2f}×", 12, weight="bold", ha="center")
    bottom = 2.37 + 0.64 * n
    note(
        0.035,
        bottom,
        "The CPU queue handles one group at a time. Its duration includes work that overlaps GPU execution. The orange segment is a ceiling on time saved.",
        10.6,
        color=muted,
    )
    note(
        0.035,
        bottom + 0.34,
        "The calculation holds CPU production, setup and checkpoint times fixed. It gives the GPU and all other work within blocks zero cost.",
        10.6,
        color=muted,
    )
    note(
        0.035,
        bottom + 0.68,
        "The two ceilings use sampling blocks alone and first use through the last forward draw, respectively. They describe a fixed workload and schedule.",
        10.6,
        color=muted,
    )
    if any(not limits[k]["passes_cuts"] for k in rows):
        note(
            0.035,
            bottom + 1.02,
            "* This run missed a diagnostic cut. Its timing is retained for engineering comparisons.",
            10.6,
            color=muted,
        )
    for suffix in ("pdf", "png"):
        fig.savefig(output / ("resource-limits." + suffix), facecolor=bg, dpi=160)
    plt.close(fig)


def charts(output, records):
    """Align costs, tail mixing and six between-run differences on one row."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Rectangle

    ink, muted, bg = "#13324A", "#476379", "#F8FAFC"
    keys = sorted(records, key=lambda k: (records[k]["alternate_target"], k != "direct"))
    n = len(keys)
    height = 4.1 + 0.315 * n
    fig = plt.figure(figsize=(17, height), facecolor=bg)

    def at(inches):
        return 1 - inches / height

    fig.text(
        0.032,
        at(0.48),
        "Planck 2018    /    Sampling efficiency",
        color=ink,
        fontsize=22,
        weight="bold",
    )
    fig.text(
        0.033,
        at(0.84),
        "ABCMB on a Tesla T4     •     Plik TTTEEE, Commander TT and SimAll EE     •     27 parameters     •     Lensed CMB without reconstruction",
        color=muted,
        fontsize=11.5,
    )
    columns = [
        ("proposals_per_s", "Proposals/s"),
        ("min_bulk_ess_per_s_first_use", "Bulk ESS/s"),
        ("min_tail_ess_per_s_first_use", "Tail ESS/s"),
    ]
    fig.text(0.033, at(1.45), "Physical sampler", color=ink, weight="bold", fontsize=12)
    fig.text(
        0.197,
        at(1.45),
        "Throughput and minimum effective sample rates",
        color=ink,
        weight="bold",
        fontsize=12,
    )
    fig.text(
        0.638,
        at(1.45),
        "Posterior mean minus CLASS, in pooled MCSE",
        color=ink,
        weight="bold",
        fontsize=12,
    )
    top = at(1.98)
    bottom = at(1.98 + 0.315 * n)
    # One shared vertical layout keeps every numerical result on its own row.
    ax = fig.add_axes([0.032, bottom, 0.936, top - bottom])
    ax.set(xlim=(0, 1), ylim=(n - 0.5, -0.5))
    ax.axis("off")
    ytrans = ax.get_xaxis_transform()

    def header(x, s, **kwargs):
        ax.annotate(
            s,
            (x, 1),
            xycoords=ytrans,
            xytext=(0, 6),
            textcoords="offset points",
            color=muted,
            fontsize=10.5,
            va="bottom",
            **kwargs,
        )

    header(0.001, "Transition or numerical change")
    for j, (_, label) in enumerate(columns):
        header(0.177 + 0.154 * j, label)
    for j, (_, label) in enumerate(UNITS.values()):
        header(0.648 + 0.058 * (j + 0.5), label, ha="center", weight="bold")
    maxima = {field: max(records[k][field] for k in keys) for field, _ in columns}
    cmap = LinearSegmentedColormap.from_list("offsets", ["#96BCCF", "#F2F5F7", "#F1B98F"])
    for i, k in enumerate(keys):
        r = records[k]
        passed = r["passes_cuts"]
        other = r["alternate_target"]
        if i and other != records[keys[i - 1]]["alternate_target"]:
            ax.axhline(i - 0.5, c="#9AABBA", lw=1.3, zorder=2)
        ax.axhspan(
            i - 0.5,
            i + 0.5,
            color=(
                ("#EFF4F7" if i % 2 else "#FFFFFF")
                if not other
                else ("#FBF1E6" if i % 2 else "#FFF9F1")
            ),
            lw=0,
            zorder=0,
        )
        color = ("#D07A37" if other else "#26757B") if passed else "#96A5B0"
        ax.text(0.002, i, LABELS[k], ha="left", va="center", fontsize=10, color=ink)
        for j, (field, _) in enumerate(columns):
            x = 0.177 + 0.154 * j
            value = r[field]
            bar = 0.085 * (value / maxima[field]) if maxima[field] > 0 else 0
            ax.barh(
                i,
                bar,
                left=x,
                height=0.46,
                color=color if passed else bg,
                edgecolor=color,
                hatch=None if passed else "////",
                lw=0.6,
            )
            ax.text(
                x + 0.132,
                i,
                f"{value:.3f}",
                ha="right",
                va="center",
                fontsize=9.7,
                weight="bold",
                color=ink,
            )
        for j, param in enumerate(UNITS):
            x = 0.648 + 0.058 * j
            if passed:
                v = r["mean_difference_in_pooled_mcse"][param]
                fill = cmap(np.clip(0.5 + v / 5, 0, 1))
                label = f"{v:+.2f}"
                high = abs(v) > 2
            else:
                fill, label, high = "#E6EBEF", "—", False
            ax.add_patch(Rectangle((x, i - 0.48), 0.057, 0.96, facecolor=fill, lw=0))
            ax.text(
                x + 0.0285,
                i,
                label,
                ha="center",
                va="center",
                fontsize=9.8,
                color=ink if passed else muted,
                weight="bold" if high else "normal",
            )
    notes = (
        "Proposal rates use warm blocks. Minimum ESS/s over 27 parameters includes setup, separate pilot and offline builds through the last forward draw.",
        "Tan rows change the numerical target. Hatching marks a failed mixing or reversal check. Those estimates are excluded from the mean comparison.",
        "MCSE = Monte Carlo standard error. Blue indicates a lower mean, orange a higher mean. Bold differences exceed two pooled MCSE. Matched runs share random inputs.",
    )
    for i, line in enumerate(notes):
        fig.text(0.033, bottom - (0.53 + i * 0.36) / height, line, fontsize=10.6, color=muted)
    for suffix in ("png", "pdf"):
        fig.savefig(output / ("efficiency." + suffix), dpi=175, facecolor=bg)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    output = args.output or args.directory
    output.mkdir(exist_ok=True, parents=True)
    control = read(args.directory / "reference" / "class.json")
    rows = list(intervals("class", control))
    alternate = []
    reports = {}
    checks = []
    estimates = []
    for key in LABELS:
        source = args.directory / key
        if not (source / "result.json").is_file():
            continue
        record, stats, series = audit(source, control, key)
        checks.extend(series)
        reports[key] = record
        if key in (
            "response",
            "bank",
            "linear",
            "population",
            "pool",
            "warp",
            "primary",
            "quadrature",
            "storage",
            "dss",
            "sss",
            "pooled",
            "offset",
            "opacity",
            "combined",
            "frame",
        ):
            estimates.extend(controlled_means(source, key, record, control))
        if record["passes_cuts"]:
            (alternate if record["alternate_target"] else rows).extend(intervals(key, stats))
    if not any(v["passes_cuts"] for v in reports.values()):
        raise ValueError("No complete run meets the diagnostic cuts")
    by_seed = {}
    for run, result in reports.items():
        by_seed.setdefault(result["seed"], set()).add(run)
    for group in by_seed.values():
        if "livepool" in group and "core" not in group:
            raise ValueError("A live foreground trial requires the first-valid control")
        if "pool" in group and "population" not in group:
            raise ValueError("Missing paired moving-grid control for the new foreground kernel")
        if "pooled" in group and not {"pool", "sss"}.issubset(group):
            raise ValueError("The combined run requires both its foreground and precision controls")
        if "frame" in group and "combined" not in group:
            raise ValueError("Need a control for the active metric")
        if "combined" in group and "opacity" not in group:
            raise ValueError("A combined CPU/GPU trial requires a matched opacity control")
        if "opacity" in group and "offset" not in group:
            raise ValueError("A thermal trial needs a matched native clock control")
        if "offset" in group and not {"primary", "pooled"}.issubset(group):
            raise ValueError("The offset run needs the moving quintic and pooled SSS controls")
        if "primary" in group and "pool" not in group:
            raise ValueError("A spline trial requires a matched native control")
        if len(group) > 1 and group - {
            "pool",
            "pooled",
            "primary",
            "offset",
            "opacity",
            "combined",
            "frame",
        } not in (
            {"population"},
            {"bank", "linear"},
            {"optimized", "fast"},
            {"core", "livepool"},
            {"population", "quadrature"},
            {"population", "quadrature", "storage"},
            {"population", "quadrature", "storage", "dss"},
            {"population", "quadrature", "storage", "sss"},
            {"population", "quadrature", "storage", "dss", "sss"},
        ):
            raise ValueError("Unexpected shared random seed")
        if len(group) > 1:
            checksums = {reports[k]["noise_sha256"] for k in group}
            if len(checksums) != 1 or not next(iter(checksums)):
                raise ValueError("Key or momentum streams differ under a paired seed")
            if "livepool" in group:
                # Both fresh launches fit the curvature from their own new derivatives.
                # Preserve both hashes and report the measured change of coordinates.
                drift = live_coordinates(args.directory, reports)
                for key in ("core", "livepool"):
                    reports[key]["fresh_metric_comparison"] = drift
            if "bank" in group or "population" in group:
                for field in ("metric_sha256", "origin_sha256"):
                    hashes = {reports[k][field] for k in group}
                    if len(hashes) != 1 or not next(iter(hashes)):
                        raise ValueError(f"Paired pilot runs disagree at {field}")
    for variant, dtype in (("quadrature", "float64"), ("storage", "float32")):
        if variant not in reports:
            continue
        if "population" not in reports or "quadrature" not in reports:
            raise ValueError("Provide the matched moving and FP64 controls")
        left, right = reports["population"], reports[variant]
        if (left["radial_grid"], right["radial_grid"]) != ("moving", "rescaled"):
            raise ValueError("Missing one of the numerical quadrature targets")
        if right["table_dtype"] != dtype or not right["grid_hash"]:
            raise ValueError("Mismatched table precision or missing fiducial reference")
        if right["grid_hash"] != reports["quadrature"]["grid_hash"]:
            raise ValueError("The two table formats use different reference cosmologies")
        if (
            variant == "storage"
            and 2 * right["table_bytes"] != reports["quadrature"]["table_bytes"]
        ):
            raise ValueError("Expected half the table bytes in the storage run")
        for field in (
            "seed",
            "dt",
            "code",
            "response_bank_hash",
            "chains",
            "rounds",
            "discard",
            "variable_response",
            "hmc_coordinates",
            "pipeline_rounds",
            "endpoint_batches",
            "endpoint_group_size",
            "endpoint",
        ):
            if left[field] != right[field]:
                raise ValueError(f"Mismatched 32-chain runs at {field}")
    for base, trial in (("population", "pool"), ("sss", "pooled"), ("pool", "primary")):
        if trial not in reports:
            continue
        left, right = reports[base], reports[trial]
        if trial == "pooled" and left["code"] != right["code"]:
            raise ValueError("The combined SSS comparison requires one revision")
        for field in (
            "seed",
            "dt",
            "response_bank_hash",
            "chains",
            "rounds",
            "discard",
            "variable_response",
            "hmc_coordinates",
            "pipeline_rounds",
            "endpoint_batches",
            "endpoint_group_size",
            "endpoint",
            "ode_precision",
            "radial_grid",
            "pilot_derivative_first_s",
        ):
            if left[field] != right[field]:
                raise ValueError(f"Paired physical trial differs at {field}")
    for name in ("dss", "sss", "pooled"):
        if name not in reports:
            continue
        if "storage" not in reports:
            raise ValueError("Expected a matched double ODE with the same compact projection")
        left, right = reports["storage"], reports[name]
        for field in (
            "seed",
            "dt",
            "response_bank_hash",
            "chains",
            "rounds",
            "discard",
            "variable_response",
            "hmc_coordinates",
            "pipeline_rounds",
            "endpoint_batches",
            "endpoint_group_size",
            "endpoint",
            "grid_hash",
            "table_dtype",
            "table_bytes",
            "radial_grid",
            "pilot_derivative_first_s",
        ):
            if left[field] != right[field]:
                raise ValueError(f"Precision trial differs at {field}")
    if "sss" in reports and "dss" in reports and reports["sss"]["code"] != reports["dss"]["code"]:
        raise ValueError("Use one source revision for both phase trials")
    if "offset" in reports:
        left, right = reports["pooled"], reports["offset"]
        if left["endpoint"] != "ordered-combined" or right["endpoint"] not in (
            "ordered-offset",
            "ordered-offset-batch",
        ):
            raise ValueError("Unrecognized comparison of full angular operators")
        for field in (
            "seed",
            "dt",
            "response_bank_hash",
            "chains",
            "rounds",
            "discard",
            "variable_response",
            "hmc_coordinates",
            "pipeline_rounds",
            "endpoint_batches",
            "endpoint_group_size",
            "grid_hash",
            "table_dtype",
            "table_bytes",
            "radial_grid",
            "pilot_derivative_first_s",
            "multiple_try",
            "ode_precision",
        ):
            if left[field] != right[field]:
                raise ValueError(f"Combined endpoint comparison differs at {field}")
            for tag in ("opacity", "combined", "frame"):
                if tag in ("combined", "frame") and field in ("table_bytes", "grid_hash"):
                    # The projected size and the new thermal geometry are pinned separately.
                    continue
                if tag in reports and reports[tag][field] != right[field]:
                    raise ValueError(f"Thermal comparison {tag} changes {field}")
        for tag in ("opacity", "combined", "frame"):
            if tag in reports and reports[tag]["endpoint"] != right["endpoint"]:
                raise ValueError("Thermal study needs identical angular transforms")
    if "frame" in reports:
        for field in (
            "thermal_history",
            "code",
            "endpoint",
            "primary_interpolation",
            "source_products",
            "time_columns",
            "grid_hash",
            "table_bytes",
            "metric_sha256",
            "origin_sha256",
            "noise_sha256",
            "response_bank_hash",
        ):
            if reports["combined"][field] != reports["frame"][field]:
                raise ValueError(f"Active metric study changed {field}")
    if "warp" in reports:
        record = reports["warp"]
        if (record["chains"], record["endpoint_group_size"], record["endpoint_batches"]) != (
            64,
            32,
            2,
        ) or (
            not record["pipeline_rounds"]
            or not record["variable_response"]
            or record["alternate_target"]
            or not record["response_bank_hash"]
            or record["ode_precision"] != "double"
        ):
            raise ValueError("Inconsistent warp production configuration")
        if (
            "pool" in reports
            and reports["pool"]["response_bank_hash"] != record["response_bank_hash"]
        ):
            raise ValueError("The warp production run changed the derivative bank")
    if "livepool" in reports:
        left, right = reports["core"], reports["livepool"]
        for field in (
            "seed",
            "dt",
            "chains",
            "rounds",
            "discard",
            "hmc_coordinates",
            "gradients_per_proposal",
            "endpoint",
            "score_kicks_per_proposal",
            "kick_ode_directions",
        ):
            if left[field] != right[field]:
                raise ValueError(f"Mismatched live foreground controls at {field}")
    if "optimized" in reports and "fast" in reports:
        left, right = reports["optimized"], reports["fast"]
        for field in (
            "seed",
            "dt",
            "chains",
            "rounds",
            "discard",
            "hmc_coordinates",
            "gradients_per_proposal",
        ):
            if left[field] != right[field]:
                raise ValueError(f"Mismatched live response schedules at {field}")
    if "bank" in reports and "linear" in reports:
        left, right = reports["bank"], reports["linear"]
        if (
            not left["response_bank_hash"]
            or left["variable_response"]
            or not right["variable_response"]
        ):
            raise ValueError("The paired kick controls must be fixed and affine, respectively")
        for field in (
            "code",
            "seed",
            "dt",
            "endpoint",
            "endpoint_batches",
            "response_bank_hash",
            "chains",
            "rounds",
            "discard",
            "hmc_coordinates",
            "pilot_derivative_first_s",
        ):
            if left[field] != right[field]:
                raise ValueError(f"Mismatched response experiment at {field}")
    motion = paired_motion(reports)
    if motion:
        write_table(output / "paired-motion.csv", motion)
    changes = list(paired_changes(args.directory, reports))
    if changes:
        write_table(output / "paired-changes.csv", changes)
    write_table(output / "prefixes.csv", checks)
    if estimates:
        write_table(output / "mean-control.csv", estimates)
    compact = [
        dict(
            run=k,
            **{t: value for t, value in rec.items() if not isinstance(value, dict)},
        )
        for k, rec in reports.items()
    ]
    write_table(output / "constraints.csv", rows)
    if alternate:
        write_table(output / "alternate-constraints.csv", alternate)
    else:
        (output / "alternate-constraints.csv").unlink(missing_ok=True)
    write_table(output / "efficiency.csv", compact)
    limits = list(resource_limits(reports))
    if limits:
        write_table(output / "resource-limits.csv", limits)
    else:
        (output / "resource-limits.csv").unlink(missing_ok=True)
    (output / "physical-hmc.json").write_text(json.dumps(reports, indent=2, allow_nan=False) + "\n")
    charts(output, reports)
    resource_chart(output, reports)


if __name__ == "__main__":
    main()
