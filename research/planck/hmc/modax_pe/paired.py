"""Replay direct likelihoods on the same cosmologies as the independent CLASS control."""

import argparse
import json
import time
from hashlib import sha256
from pathlib import Path

import numpy as np
from reference.paired_endpoints import contrast


def positions(path, dimension, batch):
    """Keep chain and time identifiers while feeding several rounds to the device."""
    with np.load(path, allow_pickle=False) as f:
        rounds, x, recorded = f["index"], f["x"], f["parts"]
    if (
        x.ndim != 3
        or x.shape[-1] != dimension
        or x.shape[0] != len(rounds)
        or recorded.shape != (*x.shape[:2], 3)
        or not np.isfinite(x).all()
        or not np.isfinite(recorded).all()
        or not np.all(np.diff(rounds) > 0)
        or batch < 1
        or x.shape[0] * x.shape[1] % batch
    ):
        raise ValueError("Incomplete or unordered posterior fixture")
    return rounds, x.reshape(-1, batch, dimension), recorded.reshape(-1, batch, 3)


def run(path, data, folder, backend, batch, reader="compact", precision="double"):
    import jax
    import jax.numpy as jnp
    import modax
    from endpoint import Endpoint
    from projection.options import Projection
    from research.planck.hmc.operator.device.options import Evolution
    from target import build_target

    from .live import ModaxEndpoint, configuration
    from .measure import begin, measured, save, snapshot

    if backend == "cuda" and precision != "double":
        raise ValueError("The cooperative comparison uses FP64 evolution")
    modax.set_precision(precision)
    report = begin(folder, backend, ["modax-solvers", "numba-enzyme-cuda"])
    spec = json.loads((Path(__file__).parents[2] / "nuisance.json").read_text())
    names, center, scale, score, _ = build_target(data, spec)
    rounds, x, original = positions(path, len(names), batch)
    seed = jnp.asarray(center[:6] + np.array([[-0.5], [0.5]]) * scale[:6])
    projection = Projection("float32", 0.125, "float32", "full")
    if backend == "modax":
        cfg = configuration(reader, 512, precision=precision)
        if cfg["kernel"]["max_step"] != 0.03:
            raise ValueError("Use the matched modax ceiling of 0.03")
        from functools import partial

        cls, arg = partial(ModaxEndpoint, precision=precision), reader
    elif backend == "cuda":
        if reader != "compact":
            raise ValueError("The full versus compact reader control only applies to modax")
        cls = Endpoint
        arg = Evolution(
            "rodas5p", align_events=True, descending=True, register_factors=True, phase_limit=True
        )
        cfg = arg.options()
    else:
        raise ValueError("Unknown backend")
    solver, setup = measured(cls, seed, 512, arg, projection, True)
    report.update(
        names=names,
        evolution=cfg,
        ode_precision=precision,
        projection=projection.options(),
        atomic_rates=True,
        setup_s=setup,
        input_sha256=sha256(path.read_bytes()).hexdigest(),
        batch=batch,
        rounds=rounds.tolist(),
        series=[],
    )
    snapshot(folder, report)
    for i, (rows, stored) in enumerate(zip(x, original, strict=True)):
        theta = jax.block_until_ready(jnp.asarray(rows))
        begin_batch = time.perf_counter()
        c, _, counts, elapsed = solver.compute(theta[:, :6], False)
        parts, ll_time = measured(score, theta, c)
        total = time.perf_counter() - begin_batch
        if c.devices() != {solver.gpu} or parts.devices() != {solver.gpu}:
            raise RuntimeError("Both the projector and likelihood must return on GPU")
        save(folder, f"batch_{i:04d}", x=rows, recorded=stored, c=c, parts=parts)
        report["series"].append(
            dict(
                total_s=total,
                stages_s=elapsed.tolist(),
                trials=counts.tolist(),
                likelihood_s=ll_time,
                peak_jax_bytes=solver.gpu.memory_stats().get("peak_bytes_in_use"),
            )
        )
        snapshot(folder, report)
        if i < 2 or (i + 1) % 8 == 0:
            print("Paired replay", backend, i + 1, len(x), total, flush=True)
    report["end"] = time.time()
    snapshot(folder, report)


def read(folder):
    report = json.loads((folder / "summary.json").read_text())
    files = sorted(folder.glob("batch_*.npz"))
    if "end" not in report or len(files) != len(report["series"]) or len(files) < 3:
        raise ValueError("Incomplete paired run")
    data = []
    for i, path in enumerate(files):
        if path.name != f"batch_{i:04d}.npz":
            raise ValueError("Unexpected batch order")
        with np.load(path, allow_pickle=False) as f:
            content = dict(f)
        if not all(np.isfinite(a).all() and len(a) == report["batch"] for a in content.values()):
            raise ArithmeticError("Invalid matched result")
        data.append(content)
    arrays = {k: np.stack([v[k] for v in data]) for k in data[0]}
    return report, arrays


def add_bands(data, names, indices, x, skies, terms, comparisons):
    """Decompose matched shifts while keeping the original importance weights."""
    import jax
    from reference.spectral_shift import attribute
    from target import build_target

    if jax.default_backend() != "cpu" or not jax.config.x64_enabled:
        raise RuntimeError("Run with a separate x64 CPU process")
    nuisance = json.loads((Path(__file__).parents[2] / "nuisance.json").read_text())
    order, _, _, score, _ = build_target(data, nuisance)
    if names != order:
        raise ValueError("Target parameter order changed")
    rounds, count, nparams = x.shape
    if len(indices) != rounds or nparams != len(names):
        raise ValueError("Expected original round and chain axes")
    points = x.reshape(-1, nparams)
    for key, stats in comparisons.items():
        left, right = key.split("_to_")
        delta = (terms[right] - terms[left]).reshape(-1, 3)
        start = terms[left].sum(-1).ravel()
        result = attribute(
            names,
            score,
            np.repeat(indices, count),
            np.tile(np.arange(count), rounds),
            points,
            skies[left].reshape(-1, 4, 2509),
            skies[right].reshape(-1, 4, 2509),
            delta,
            start,
        )
        predicted = [stats["parameters"][name]["shift_in_sd"] for name in names[:6]]
        np.testing.assert_allclose(result["sd_shift"], predicted, rtol=1.0e-6, atol=5.0e-8)
        stats["bands"] = result


def check_control(left, right):
    """Vary only arithmetic, the coefficient layout or the frozen equations."""
    a, b = left["evolution"], right["evolution"]
    if left["name"] != "modax" or a["variant"] != "compact" or left["ode_precision"] != "double":
        raise ValueError("Use compact FP64 modax for the baseline")
    test = right["ode_precision"], b["variant"]
    if test not in (("single", "compact"), ("double", "full"), ("double", "reduced")):
        raise ValueError("Change one factor in the FP64 compact control")
    expected = dict(a["options"])
    expected["compact"] = b["variant"] != "full"
    if b["variant"] == "reduced":
        expected["drop_frozen"] = True
    expected["lu"] = "fp32" if right["ode_precision"] == "single" else "fp64"
    if b != dict(a, variant=b["variant"], options=expected):
        raise ValueError("Unmatched modax controls")


def report_pair(reference, cuda, modax, bands_data=None, *, modax_control=False):
    from .compare import spectra

    a, left = read(cuda)
    b, right = read(modax)
    config = json.loads((reference / "config.json").read_text())
    for attr in (
        "names",
        "batch",
        "rounds",
        "device",
        "input_sha256",
        "atomic_rates",
        "projection",
    ):
        if a[attr] != b[attr]:
            raise ValueError(f"Mismatched {attr}")
    if modax_control:
        check_control(a, b)
    elif a["name"] != "cuda":
        raise ValueError("Use CUDA as the first method or request the compact modax control")
    if b["name"] != "modax" or config["names"] != a["names"]:
        raise ValueError("Check method and parameter order")
    for key in ("recorded", "x"):
        np.testing.assert_array_equal(left[key], right[key])
    np.testing.assert_allclose(left["parts"][..., 3], right["parts"][..., 3], rtol=0, atol=1.0e-10)
    records = []
    ref_skies = []
    for i, index in enumerate(a["rounds"]):
        if index != config["first"] + i * config["stride"]:
            raise ValueError("Mismatched reference positions")
        with np.load(reference / f"row_{index:06d}.npz", allow_pickle=False) as f:
            records.append((f["x"], f["abcmb"][:, :3], f["cobaya"][:, :3]))
            if bands_data is not None:
                ref_skies.append(f["c"])
    x, stored, cpu = (np.stack(q) for q in zip(*records, strict=True))
    np.testing.assert_array_equal(x, left["x"].reshape(x.shape))
    np.testing.assert_array_equal(stored, left["recorded"].reshape(stored.shape))
    # Both methods are reweighted relative to the recorded posterior.
    terms = dict(
        replay=left["parts"][..., :3].reshape(stored.shape) - stored,
        modax=right["parts"][..., :3].reshape(stored.shape) - stored,
        CLASS=cpu - stored,
    )
    comparisons = {
        f"{u}_to_{v}": contrast(x, terms[u], terms[v], a["names"])
        for u, v in [("replay", "modax"), ("replay", "CLASS"), ("modax", "CLASS")]
    }
    if bands_data is not None:
        skies = dict(replay=left["c"], modax=right["c"], CLASS=np.stack(ref_skies))
        add_bands(bands_data, a["names"], a["rounds"], x, skies, terms, comparisons)
    costs = {}
    baseline = "modax_control" if modax_control else "cuda"
    for label, source in ((baseline, a), ("modax", b)):
        stats = source["series"][2:]
        duration = np.asarray([s["total_s"] for s in stats])
        costs[label] = dict(
            batches=len(stats),
            median_s=float(np.median(duration)),
            mean_s=float(np.mean(duration)),
            mean_stages_s=np.mean(
                [v["stages_s"] + [v["likelihood_s"]] for v in stats], axis=0
            ).tolist(),
            points_per_s=float(source["batch"] / duration.mean()),
            max_peak_jax_bytes=max((s["peak_jax_bytes"] or 0 for s in stats), default=0),
        )
    delta = np.asarray(spectra(left["c"], right["c"])["max_abs_Dl"])
    return dict(
        device=a["device"],
        replay_backend=baseline,
        reader=b["evolution"]["variant"],
        ode_precision=b.get("ode_precision", "double"),
        batch=a["batch"],
        excluded_warmup_batches=2,
        points=int(np.prod(x.shape[:2])),
        distinct=len(np.unique(x.reshape(-1, x.shape[-1]), axis=0)),
        stages=["background", "perturbations", "projection", "score"],
        timings=costs,
        spectra=["TT", "EE", "BB", "TE"],
        max_abs_Dl_uK2=delta.max(axis=(0, 1)).tolist(),
        changes=comparisons,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    tasks = parser.add_subparsers(dest="action", required=True)
    play = tasks.add_parser("run")
    play.add_argument("backend", choices=["cuda", "modax"])
    play.add_argument("positions", type=Path)
    play.add_argument("data", type=Path)
    play.add_argument("output", type=Path)
    play.add_argument("--batch", type=int, default=8)
    play.add_argument("--reader", choices=["compact", "full", "reduced"], default="compact")
    play.add_argument("--precision", choices=["double", "single"], default="double")
    analyze = tasks.add_parser("compare")
    analyze.add_argument("reference", type=Path)
    analyze.add_argument("baseline", type=Path)
    analyze.add_argument("modax", type=Path)
    analyze.add_argument("output", type=Path)
    analyze.add_argument("--bands-data", type=Path, help="Planck directory for Plik band shifts")
    analyze.add_argument(
        "--modax-control",
        action="store_true",
        help="Use the compact FP64 modax replay as the baseline",
    )
    args = parser.parse_args()
    if args.action == "run":
        run(
            args.positions,
            args.data,
            args.output,
            args.backend,
            args.batch,
            args.reader,
            args.precision,
        )
    else:
        study = report_pair(
            args.reference,
            args.baseline,
            args.modax,
            args.bands_data,
            modax_control=args.modax_control,
        )
        args.output.write_text(json.dumps(study, indent=2, allow_nan=False) + "\n")
        print(study["timings"])
