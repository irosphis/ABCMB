"""Time two physical Planck kicks using exactly the same direct histories and backgrounds."""

import time

import jax
import numpy as np

from .measure import measured, save, snapshot


def compare(out, log, rows, recorded, prepare, controls, arms):
    """Both arms return the spectra, raw score and smooth physical force for one batch."""
    labels = tuple(arms)
    if labels != ("columns", "adjoint") or len(rows) < 6:
        raise ValueError("Expected a matched six-batch optical run")
    audit = log["optical_work"] = dict(start=time.time(), cold={}, times=[], physical=True)
    for i, y in enumerate(rows[:6]):
        inputs = prepare(y)
        if i == 0:
            for name in labels:
                result, cost = measured(arms[name], *inputs)
                audit["cold"][name] = cost
                print("Optical setup", name, cost, flush=True)
                del result
                snapshot(out, log)
        costs = {}
        results = {}
        for name in labels[::-1] if i % 2 else labels:
            results[name], costs[name] = measured(arms[name], *inputs)
        for name in labels:
            c, parts, grad = results[name]
            if c.shape != (8, 4, 2509) or parts.shape != (8, 4) or grad.shape != (8, 27):
                raise ValueError("Incorrect spectral or gradient layout")
            if any(a.devices() != {jax.devices()[0]} for a in results[name]):
                raise RuntimeError("The projected forces must remain on the GPU")
            save(
                out,
                f"optics_{name}_{i:03d}",
                rows=y,
                c=c,
                parts=parts,
                grad=grad,
                recorded=recorded[i],
            )
        cost = dict(batch=i, seconds=costs)
        cost["baseline_shift"] = float(abs(results["columns"][1] - controls[i]["parts"]).max())
        audit["times"].append(cost)
        print("Projection and score", i + 1, costs, flush=True)
        del inputs, results
        snapshot(out, log)
    audit["end"] = time.time()


def summarize(folder, audit, scales):
    from .compare_disco import records
    from .compare_forces import forces

    if len(audit["times"]) != 6:
        raise ValueError("Incomplete optical comparison")
    data = {}
    times = {}
    for key in ("columns", "adjoint"):
        times[key] = np.asarray([row["seconds"][key] for row in audit["times"]])
        if np.any(times[key] <= 0) or not np.isfinite(times[key]).all():
            raise ArithmeticError("Invalid device timings")
        data[key] = records(
            folder, [f"optics_{key}_{i:03d}" for i in range(6)], ("rows", "parts", "grad", "c")
        )
    ref, cand = data.values()
    np.testing.assert_array_equal(ref["rows"], cand["rows"])
    np.testing.assert_allclose(ref["parts"][:, 3], cand["parts"][:, 3], rtol=0, atol=1.0e-9)
    scatter = (ref["rows"] - ref["rows"].mean(0)) / np.sqrt(len(ref["rows"]) - 1)
    delta = cand["parts"][:, :3] - ref["parts"][:, :3]
    mult = np.arange(2509, dtype=np.float64)
    ratio = times["columns"] / times["adjoint"]
    return dict(
        cold=audit["cold"],
        seconds={k: v.tolist() for k, v in times.items()},
        mean={k: float(v.mean()) for k, v in times.items()},
        median_paired_ratio=float(np.median(ratio)),
        range=[float(ratio.min()), float(ratio.max())],
        max_baseline_change=max(t["baseline_shift"] for t in audit["times"]),
        max_loglike_change=float(np.max(abs(delta.sum(1)))),
        raw_simall_changes=int(np.count_nonzero(abs(delta[:, 2]) > 1e-9)),
        max_abs_Dl_uK2=np.max(
            abs(cand["c"] - ref["c"]) * mult * (mult + 1) / (2 * np.pi), axis=(0, 2)
        ).tolist(),
        smooth=forces(ref["grad"], cand["grad"], scales, scatter),
    )
