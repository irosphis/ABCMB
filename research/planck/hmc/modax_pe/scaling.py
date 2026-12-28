"""Resident-input batch scaling using distinct cosmologies on the same device."""

import time

import jax
import numpy as np
from forward.common import fixture

from .measure import FIELDS, digest, save, snapshot, timed
from .rsa import held_histories


def prepare(folder, waves, background, encode):
    """Run each new background once, in pairs matching the original configuration."""
    (folder / "batches").mkdir(exist_ok=True)
    for dual in (False, True):
        for i, pair in enumerate(fixture()[1:4], 1):
            z, dz, _ = background(jax.device_put(pair[:, :6]), dual)
            physical = encode(z, dz)
            save(
                folder / "batches",
                f"{int(dual)}_{i}",
                rows=pair,
                k=waves,
                **dict(zip(FIELDS, physical, strict=True)),
            )


def batch(folder, waves, dual, count):
    """Do not replicate a row or assume equal backgrounds across the batch."""
    if count not in (1, 2, 4, 8):
        raise ValueError("Expected 1, 2, 4 or 8 distinct physical rows")
    label = "dual" if dual else "value"
    paths = [folder / "packed" / (label + ".npz")]
    paths.extend(folder / "batches" / f"{int(dual)}_{i}.npz" for i in range(1, count // 2))
    columns = [[] for _ in FIELDS]
    for i, path in enumerate(paths):
        with np.load(path) as raw:
            np.testing.assert_array_equal(raw["rows"], fixture()[i])
            np.testing.assert_array_equal(raw["k"], waves)
            for blocks, key in zip(columns, FIELDS, strict=True):
                physical = raw[key]
                if physical.shape[:2] != (5 if dual else 1, 2):
                    raise ValueError("Wrong tangent layout")
                blocks.append(physical)
    rows = fixture().reshape(-1, fixture().shape[-1])[:count, :6]
    if np.unique(rows[:, :4], axis=0).shape[0] != count:
        raise ValueError("Duplicate evolution inputs")
    values = tuple(np.concatenate(a, axis=1)[:, :count] for a in columns)
    return rows, jax.block_until_ready(jax.device_put(values))


def executable(fn, data):
    """Compile without allocating a live history. Record XLA's buffer estimates."""
    begin = time.perf_counter()
    program = fn.lower(*data).compile()
    elapsed = time.perf_counter() - begin
    memory = program.memory_analysis()
    fields = (
        "argument_size_in_bytes",
        "output_size_in_bytes",
        "temp_size_in_bytes",
        "alias_size_in_bytes",
    )
    stats = None if memory is None else {s: int(getattr(memory, s)) for s in fields}
    return program, dict(prepare_s=elapsed, xla_bytes=stats)


def sweep(out, folder, report, waves, bind, *, deadline, phase_scan=None):
    """Use one warmed binary per direction count, recompiling shape-specific XLA glue.

    Include the baseline two-row measurement in the primary report. New rows
    are added only outside the timed section. The original rows have identical
    physical inputs and must reproduce the original full history.
    """
    held_histories(out, folder, report, bind(False, 2), deadline)
    result = report["scaling"] = {}
    for count in (1, 4, 8):
        for dual in (False, True):
            label = "dual" if dual else "value"
            baseline = report["calls"][label]["evolution"]
            last = result.get(f"{label}_4", baseline)
            cost = last.get("median_s", last["first_s"])
            if time.time() + 60 + 8 * cost >= deadline:
                result["stop"] = "insufficient remaining measurement time"
                snapshot(out, report)
                return
            info = jax.devices()[0].memory_stats() or {}
            if (
                dual
                and count == 8
                and info.get("peak_bytes_in_use", 0) > 0.58 * info.get("bytes_limit", np.inf)
            ):
                result["stop"] = "previous peak too high for another doubling"
                snapshot(out, report)
                return
            rows, data = batch(folder, waves, dual, count)
            run = bind(dual, count)
            scan = phase_scan is not None and dual and count == 8
            if scan:
                # The control exhausted a 15 GiB T4 at eight simultaneous joint
                # solves. Do not execute that allocation again just to size it.
                old, before = executable(run, data)
                del old
                run, after = executable(phase_scan(count), data)
                report["phase_storage"] = dict(count=count, unrolled=before, scanned=after)
                print("Phase storage", report["phase_storage"], flush=True)
                snapshot(out, report)
            try:
                output, stats = timed(run, data, 3)
            except jax.errors.JaxRuntimeError as exc:
                if not scan or "RESOURCE_EXHAUSTED" not in str(exc):
                    raise
                # Preserve smaller valid measurements and explicitly mark this
                # size as missing. No microbatch is counted as an eight-row call.
                result["stop"] = f"dual_{count} failed: {str(exc).splitlines()[0]}"
                snapshot(out, report)
                print("Scaling", report["name"], result["stop"], flush=True)
                return
            stats["scan_phases"] = scan
            if scan:
                stats["first_execution_s"] = stats["first_s"]
                stats["first_s"] += after["prepare_s"]
            h, status = output[:2]
            checks = np.asarray(status)
            if h.shape != (5 if dual else 1, count, 200, 500, 25):
                raise ValueError("Unexpected batch output shape")
            if np.any(checks[..., 0]) or np.any(checks[..., 3] != 500):
                raise ArithmeticError("Invalid batch integration")
            if not bool(jax.numpy.all(jax.numpy.isfinite(h))):
                raise ArithmeticError("Nonfinite batch history")
            n = min(2, count)
            base = np.load(folder / report["name"] / f"{label}.npy", mmap_mode="r")
            ref = base[:, :n]
            got = np.asarray(h[:, :n])
            axes = (1, 2, 3, 4)
            norm = np.sqrt(np.sum(ref**2, axis=axes))
            diff = np.sqrt(np.sum((got - ref) ** 2, axis=axes))
            stats.update(
                count=count,
                rows_sha256=digest(rows),
                attempts=int(checks[..., 1].sum()),
                rejected=int(checks[..., 2].sum()),
                common_relative_l2=(diff / np.maximum(norm, 1e-25)).tolist(),
                common_max_abs=float(np.max(np.abs(got - ref))),
                common_identical=bool(np.array_equal(got, ref)),
                cosmologies_per_s=count / stats["median_s"],
            )
            if scan:
                with np.load(out / "dual.npz", allow_pickle=False) as control:
                    stats["common_counter_mismatches"] = int(
                        np.count_nonzero(np.any(checks[:n] != control["stats"][:n], axis=-1))
                    )
                if len(output) > 2:
                    save(out, f"{label}_{count}_scanned", stats=checks, work=output[2])
            result[f"{label}_{count}"] = stats
            snapshot(out, report)
            print(
                "Scaling",
                report["name"],
                label,
                count,
                stats["median_s"],
                stats["common_relative_l2"],
                flush=True,
            )
            del base, ref, got, data, output, h, status
