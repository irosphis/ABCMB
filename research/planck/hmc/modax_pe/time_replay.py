"""Measure a frozen time-panel contraction and compare its complete physical scores."""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
from projection import angular, multipoles, shared_sky, source_product, time_panels

from .source_replay import measure, setup


def read(folder):
    meta = json.loads((folder / "index.json").read_text())
    if len(meta["pairs"]) != meta["target_pairs"]:
        raise ValueError("Capture is incomplete")
    pieces = []
    for i, pair in enumerate(meta["pairs"]):
        part = folder / f"pair{i:03d}.npz"
        if pair["index"] != i or hashlib.sha256(part.read_bytes()).hexdigest() != pair["sha256"]:
            raise ValueError("Unverified physical pair")
        with np.load(part, allow_pickle=False) as f:
            pieces.append(dict(f))
    data = {k: np.concatenate([p[k] for p in pieces]) for k in pieces[0]}
    if hashlib.sha256(data["rows"].tobytes()).hexdigest() != meta["input_sha256"]:
        raise ValueError("Input order changed")
    if hashlib.sha256((folder / "grid.npz").read_bytes()).hexdigest() != meta["grid_sha256"]:
        raise ValueError("Unverified optical grid")
    with np.load(folder / "grid.npz", allow_pickle=False) as f:
        grid = dict(f)
    return meta, data, grid


def initialize(grid):
    arrays = jax.tree.map(jnp.asarray, grid)
    ss = SimpleNamespace(
        k_axis_transfer=arrays["k"],
        k_node_matrix=arrays["m"],
        scale_pol=arrays["pol"],
        lensing_ells_indices=arrays["idx"],
        use_bessel_tables=True,
        ksets=True,
    )
    spec = shared_sky.Schedule(bounded=True, reduce_waves=True)
    (blocks, cache), cold = measure(
        lambda: shared_sky.build(
            ss, arrays["chi"], arrays["measure"], spec, dtype=jnp.float64, store_single=True
        )
    )
    panels = jax.tree.map(jnp.asarray, time_panels.plan())
    change = jax.jit(time_panels.radial)

    def compress():
        return cache._replace(
            tables=tuple(
                jax.block_until_ready(change(tile, cache.chi, panels))
                if lo >= time_panels.START_WAVE
                else tile
                for tile, (lo, *_) in zip(cache.tables, blocks, strict=True)
            )
        )

    small, cost = measure(compress)

    def base(table, fields, scales, w):
        return shared_sky.apply(
            ss,
            table,
            blocks,
            spec,
            fields[None],
            scales,
            None,
            quadrature=w,
            product=source_product.PRODUCTS["separate32"],
        )

    projected = time_panels.operator(ss, blocks, spec)

    def compact(table, fields, scales, w):
        return projected(table, panels, fields, scales, w)

    funcs = [jax.jit(base), jax.jit(compact)]
    tables = [cache, small]
    sizes = [sum(x.nbytes for x in jax.tree.leaves(t.tables)) for t in tables]
    record = time_panels.metadata(blocks)
    if sizes != [record["master_table_bytes"] // 2, record["table_bytes"]]:
        raise ValueError("Mismatched radial table layouts")
    return (
        funcs,
        tables,
        dict(
            build_s=cold,
            project_tables_s=cost,
            table_bytes=sizes,
            time_projection=record["time_projection"],
        ),
    )


def report_error(x, y):
    d = y - x
    if x.shape != y.shape or not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("Bad spectra")
    norm = np.linalg.norm(x, axis=-1)
    if np.any(norm == 0):
        raise ValueError("Empty spectrum")
    return dict(
        max_abs=np.max(abs(d), axis=(0, 2)).tolist(),
        max_relative_l2=np.max(np.linalg.norm(d, axis=-1) / norm, axis=0).tolist(),
    )


def stats(meta):
    device = jax.devices()[0]
    return dict(
        device=device.device_kind,
        backend=device.platform,
        jax=jax.__version__,
        input_sha256=meta["input_sha256"],
        source_sha256=meta["source_sha256"],
        count=2 * len(meta["pairs"]),
        methods=["full", "panels"],
    )


def radial(folder, out, width):
    meta, x, grid = read(folder)
    funcs, tables, details = initialize(grid)
    report = stats(meta)
    count = len(x["rows"])
    if width < 1 or count % width:
        raise ValueError("Require complete batches")
    report.update(details, width=width, compiled=[], cold=[], times=[])
    results = [[], []]
    first = tuple(jnp.asarray(y[:width]) for y in (x["fields"], x["s"], x["w"]))
    for j, f in enumerate(funcs):
        args = jax.block_until_ready((tables[j], *first[:2], first[2][None]))
        _, dt = measure(f, *args)
        e = f.lower(*args).compile().memory_analysis()
        report["cold"].append(dt)
        report["compiled"].append(
            dict(temp_bytes=e.temp_size_in_bytes, argument_bytes=e.argument_size_in_bytes)
        )
        print("Compiled radial", j, dt, report["compiled"][-1], flush=True)
    for i, start in enumerate(range(0, count, width)):
        f, s, w = jax.block_until_ready(
            tuple(jnp.asarray(v[start : start + width]) for v in (x["fields"], x["s"], x["w"]))
        )
        times = [[], []]
        outputs = [None, None]
        for j in (0, 1, 1, 0) if i % 2 == 0 else (1, 0, 0, 1):
            outputs[j], dt = measure(funcs[j], tables[j], f, s, w[None])
            times[j].append(dt)
        report["times"].append(times)
        for j, v in enumerate(outputs):
            results[j].append(np.asarray(v[0]))
        print("Warm radial", start, np.mean(times, axis=1), flush=True)
    raw = np.stack([np.concatenate(x) for x in results])
    raw[..., : x["low"].shape[-1]] += x["low"][None]
    dt = np.mean(report["times"], axis=-1)
    ell = np.asarray(shared_sky.bessel.table_ells(grid["idx"]))
    report.update(
        median_s=np.median(dt, axis=0).tolist(),
        paired_median=float(np.median(dt[:, 0] / dt[:, 1])),
        faster=int(np.sum(dt[:, 1] < dt[:, 0])),
        nodes=report_error(*raw),
        node_D=report_error(*(raw * ell * (ell + 1) / (2 * np.pi))),
        order=["TT", "TE", "EE"],
    )
    np.savez(out / "nodes.npz", raw=raw, rows=x["rows"])
    report["nodes_sha256"] = hashlib.sha256((out / "nodes.npz").read_bytes()).hexdigest()
    (out / "radial.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("Radial", report["median_s"], report["node_D"], flush=True)


def streamed(folder, out):
    """Compare streamed construction with projected full-cache nodes on the same rows."""
    from projection import common_grid
    from .common_value import audit

    meta, x, grid = read(folder)
    r = json.loads((out / "radial.json").read_text())
    if (
        r["input_sha256"] != meta["input_sha256"]
        or hashlib.sha256((out / "nodes.npz").read_bytes()).hexdigest() != r["nodes_sha256"]
    ):
        raise ValueError("Invalid primary replay")
    with np.load(out / "nodes.npz", allow_pickle=False) as f:
        np.testing.assert_array_equal(f["rows"], x["rows"])
        expected = f["raw"][1]
    width = r["width"]
    arrays = jax.tree.map(jnp.asarray, grid)
    ss = SimpleNamespace(
        k_axis_transfer=arrays["k"],
        k_node_matrix=arrays["m"],
        scale_pol=arrays["pol"],
        k_pivot=float(grid["pivot"]),
        lensing_ells_indices=arrays["idx"],
        use_bessel_tables=True,
        ksets=True,
    )
    spec = shared_sky.Schedule(bounded=True, reduce_waves=True)
    blocks, cache, info, high = time_panels.builder(ss, arrays["chi"], arrays["measure"], spec)
    info.update(tiles=blocks, source_products="separate32", schedule=dict(radials=3, margin=0.06))
    scales = x["s"].reshape(-1, 1, width)
    checks = audit(scales, info, len(scales), width)
    if checks["moving_fallback"]:
        raise ValueError("The high-wave replay requires in-domain positions")

    @jax.jit
    def run(table, fields, ratios, rows):
        params = dict(A_s=jnp.exp(rows[:, 4]) * 1e-10, n_s=rows[:, 5])
        zeros = jnp.zeros((1, len(fields), 2, 36, 128), jnp.float64)
        return common_grid.reduce_nodes(
            ss,
            table,
            blocks,
            spec,
            fields,
            ratios,
            zeros,
            params,
            product=source_product.PRODUCTS["separate32"],
            high_wave=high,
        )

    observed = np.concatenate(
        [
            np.asarray(
                run(cache, *(jnp.asarray(x[n][i : i + width]) for n in ("fields", "s", "rows")))
            )
            for i in range(0, len(expected), width)
        ]
    )
    observed[..., : x["low"].shape[-1]] += x["low"]
    if not np.isfinite(observed).all():
        raise ArithmeticError("Invalid streamed sky")
    np.testing.assert_allclose(observed, expected, rtol=1e-12, atol=1e-28, equal_nan=False)
    report = stats(meta)
    report.update(
        nodes_sha256=r["nodes_sha256"],
        width=width,
        audit=checks,
        time_projection=info["time_projection"],
        relative_l2=float(np.linalg.norm(observed - expected) / np.linalg.norm(expected)),
        max_abs=float(np.max(abs(observed - expected))),
    )
    (out / "stream.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("Streamed", report["relative_l2"], checks, flush=True)


def score(folder, out, data):
    meta, x, grid = read(folder)
    report = stats(meta)
    r = json.loads((out / "radial.json").read_text())
    if (
        r["input_sha256"] != meta["input_sha256"]
        or hashlib.sha256((out / "nodes.npz").read_bytes()).hexdigest() != r["nodes_sha256"]
    ):
        raise ValueError("Invalid primary replay")
    with np.load(out / "nodes.npz", allow_pickle=False) as f:
        np.testing.assert_array_equal(f["rows"], x["rows"])
        raw = f["raw"]
    score_pair(report, x, grid, raw, r["nodes_sha256"], data)
    (out / "scores.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def score_pair(report, x, grid, raw, node_hash, data):
    """Apply one lensing, unit and likelihood convention to two primary skies."""
    from target import build_target

    ss = setup(jnp.asarray(x["rows"][:2, :6])).SS
    np.testing.assert_array_equal(ss.lensing_ells_indices, grid["idx"])
    np.testing.assert_array_equal(ss.lensing_ells, grid["angle"])
    np.testing.assert_array_equal(ss.ells, grid["out"])
    geometry, setup_s = measure(angular.geometry, ss)
    matrix = jnp.asarray(multipoles.matrix(*multipoles.basis(ss), degree=5, dl=False))
    spec = json.loads((Path(__file__).parents[2] / "nuisance.json").read_text())
    _, _, _, evaluate, _ = build_target(data, spec)

    @jax.jit
    def sky(geom, nodes, pp):
        primary = jnp.matmul(nodes, matrix.T, precision="highest")
        out = angular.correlate(geom, primary, pp, len(ss.ells))
        cls = jnp.stack([out[i][ss.ells - 2] for i in (0, 2, 4, 1)])
        return jnp.pad(cls, ((0, 0), (2, 0))) * (2.7255e6) ** 2

    rows = jnp.asarray(x["rows"])
    outputs = []
    for j, nodes in enumerate(raw):
        skies = []
        for q, y in enumerate(nodes):
            skies.append(
                jax.block_until_ready(sky(geometry, jnp.asarray(y), jnp.asarray(x["pp"][q])))
            )
        cls = jnp.stack(skies)
        parts = jax.block_until_ready(evaluate(rows, cls))
        if (
            cls.shape != (len(rows), 4, 2509)
            or parts.shape != (len(rows), 4)
            or not np.isfinite(parts).all()
        ):
            raise ArithmeticError("Bad Planck replay")
        outputs.append((np.asarray(cls), np.asarray(parts)))
        print("Scored", j, len(rows), flush=True)
    (a, l), (b, u) = outputs
    delta = u - l
    ell = np.arange(a.shape[-1])
    np.testing.assert_array_equal(delta[:, 3], 0)
    report.update(
        geometry_s=setup_s,
        nodes_sha256=node_hash,
        order=["TT", "EE", "BB", "TE"],
        lensed_cl=report_error(a, b),
        lensed_D=report_error(a * ell * (ell + 1) / (2 * np.pi), b * ell * (ell + 1) / (2 * np.pi)),
        components=["Plik", "Commander", "SimAll", "prior"],
        reconstruction=False,
        parts=l.tolist(),
        delta=delta.tolist(),
        max_abs_delta=np.max(abs(delta), axis=0).tolist(),
        max_abs_total=float(np.max(abs(delta.sum(1)))),
        rms_total=float(np.sqrt(np.mean(delta.sum(1) ** 2))),
        lowe_changed_scores=int(np.count_nonzero(delta[:, 2])),
    )
    print("Planck", report["max_abs_delta"], report["rms_total"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--width", type=int, default=16)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--check-stream",
        action="store_true",
        help="Verify streamed execution against the two-cache replay",
    )
    mode.add_argument(
        "--score", type=Path, help="Compare saved nodes with the Planck baseline data"
    )
    args = parser.parse_args()
    if not jax.config.x64_enabled:
        raise ValueError("Require FP64 geometry")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.score:
        score(args.folder, args.out, args.score)
    elif args.check_stream:
        streamed(args.folder, args.out)
    else:
        radial(args.folder, args.out, args.width)
