"""Recover a complete chain prefix when a long accelerator allocation disappears."""

import hashlib
import json
import shutil
from pathlib import Path

import jax
import numpy as np

FIELDS = ("key", "z", "value", "force", "parts")


def file_digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def contract(args, report):
    """Freeze the physical inputs, kernel, executable options and initial arrays."""
    options = {
        k: v
        for k, v in vars(args).items()
        if k not in {"out", "data", "positions", "blocks", "warm", "resume_from", "pilot_bank"}
    }
    data = Path(args.data) / "baseline"
    inputs = {
        str(p.relative_to(data)): file_digest(p) for p in sorted(data.rglob("*")) if p.is_file()
    }
    if not inputs:
        raise ValueError("Missing Planck data for the run signature")
    folder = Path(__file__).parents[1]
    # Use source bytes too. Standalone invocations do not always have a git checkout.
    source = {
        str(p.relative_to(folder)): file_digest(p)
        for p in sorted(folder.rglob("*"))
        if p.suffix in (".py", ".cc", ".cu", ".h", ".cuh", ".json") and p.is_file()
    }
    source["nuisance"] = file_digest(folder.parent / "nuisance.json")
    # Launcher scripts can change to supply a new output or restart path.
    # Bind the solver tree and optional numerical patch, not the launch directory.
    for name in ("tree.txt", "solver.patch"):
        if Path(name).is_file():
            source[name] = file_digest(Path(name))
    if "tree.txt" not in source:
        abcmb = folder.parents[2] / "abcmb"
        source["abcmb"] = {
            str(p.relative_to(abcmb)): file_digest(p)
            for p in sorted(abcmb.rglob("*.py"))
            if p.is_file()
        }
    signature = dict(
        options=options, data=inputs, source=source, positions=file_digest(args.positions)
    )
    pilot_bank = getattr(args, "pilot_bank", None)
    if pilot_bank is not None:
        bank_digest = file_digest(pilot_bank)
        if bank_digest != args.bank_sha256 or bank_digest != report["pilot_bank"]["sha256"]:
            raise ValueError("Changed physical pilot bank since preparation")
        signature["pilot_bank_sha256"] = bank_digest
    if report.get("primary_spline"):
        signature["primary_spline"] = report["primary_spline"]
    if report.get("live_band"):
        signature["live_band"] = report["live_band"]
    if report.get("common_grid"):
        signature["common_grid_reference_sha256"] = report["common_grid"]["reference_sha256"]
        if report["common_grid"].get("evolution_profile") is not None:
            signature["evolution_profile"] = report["common_grid"]["evolution_profile"]
        if report["common_grid"].get("projection_profile") is not None:
            signature["projection_profile"] = report["common_grid"]["projection_profile"]
            signature["time_projection"] = report["common_grid"]["time_projection"]
        if report["common_grid"].get("lens_residual") is not None:
            signature["lens_residual"] = report["common_grid"]["lens_residual"]
    for k in (
        "device",
        "jax",
        "packages",
        "kernel",
        "metric_sha256",
        "origin_sha256",
        "names",
        "schedule",
    ):
        signature[k] = report.get(k)
    for name in ("initial", "metric"):
        with np.load(args.out / (name + ".npz"), allow_pickle=False) as f:
            signature[name] = {
                k: [str(a.dtype), a.shape, hashlib.sha256(a.tobytes()).hexdigest()]
                for k, a in f.items()
            }
    return hashlib.sha256(
        json.dumps(signature, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def names(i):
    return tuple(f"{stem}_{i:04d}.npz" for stem in ("block", "sky", "carry"))


def seal(out, i, record):
    """The atomic report written after this call is the commit point for block i."""
    carry = out / names(i)[-1]
    tmp = carry.with_suffix(".part")
    shutil.copyfile(out / "checkpoint.npz", tmp)
    tmp.replace(carry)
    record["files_sha256"] = [file_digest(out / k) for k in names(i)]


def load_carry(path, example, index):
    with np.load(path, allow_pickle=False) as f:
        if int(f["block"]) != index:
            raise ValueError("Checkpoint index mismatch")
        fields = (*FIELDS, "retained_c", "iteration") if len(example) >= 7 else FIELDS
        if len(example) == 8:
            fields = (*fields, "retained_columns")
        values = tuple(f[k] for k in fields)
    for a, b in zip(values, example, strict=True):
        if a.shape != b.shape or a.dtype != b.dtype or not np.isfinite(a).all():
            raise ValueError("Incompatible or nonfinite sampler state")
    return values


def recover(args, report, initial, device):
    """Start fresh or import verified blocks into a new output directory.

    Only accept input from the same model and the same initial numerical
    evaluation. Require a new block to supply an independent reverse replay.
    """
    out = args.out
    token = report["stream_sha256"] = contract(args, report)
    src = args.resume_from
    if src is None:
        return 0, initial
    previous = json.loads((src / "summary.json").read_text())
    if previous.get("stream_sha256") != token:
        raise ValueError("Different physical problem, initial state or numerical build")
    series = previous["series"]
    if previous["completed"] != len(series) * args.block:
        raise ValueError("Inconsistent saved prefix")
    if len(series) > args.blocks:
        raise ValueError("Do not truncate a chain to a shorter requested run")
    count = min(len(series), args.blocks - 1)
    # A disconnected client may have downloaded the new summary before
    # the last block. Only an absent final file may shorten this prefix.
    if count and not all((src / f).is_file() for f in names(count - 1)):
        count -= 1
    if count < 1:
        raise ValueError("No complete prefix to resume. Start a fresh run.")
    for i, row in enumerate(series[:count]):
        if row["files_sha256"] != [file_digest(src / name) for name in names(i)]:
            raise ValueError(f"Block {i} does not match its recorded digest")
    carry = load_carry(src / names(count - 1)[-1], initial, count - 1)
    key = jax.random.PRNGKey(args.seed)
    for _ in range(count * args.block):
        key = jax.random.split(key, 3)[0]
    np.testing.assert_array_equal(carry[0], key)
    if len(carry) >= 7 and int(carry[6]) != count * args.block:
        raise ValueError("The conditional random stream does not match the chain prefix")
    with np.load(src / names(count - 1)[0], allow_pickle=False) as b:
        for v, k in ((carry[1], "z"), (carry[2], "logp"), (carry[4], "retained")):
            np.testing.assert_array_equal(v, b[k][-1])

    for i in range(count):
        for name in names(i):
            shutil.copyfile(src / name, out / name)
    # Retain each allocation's samples for peak-memory accounting.
    missing = previous.get("missing_boards", 0)
    for index, path in enumerate(
        [*sorted(src.glob("earlier_*.csv")), src.parent / "gpu_samples.csv"]
    ):
        if path.is_file():
            shutil.copyfile(path, out / f"earlier_{index:04d}.csv")
        else:
            missing += 1
    report.update(
        missing_boards=missing,
        series=series[:count],
        completed=count * args.block,
        first_start=previous.get("first_start", previous["start"]),
        resumed_blocks=count,
        previous_blocks=len(series),
    )
    print("Restored complete blocks", count, "of", len(series), flush=True)
    return count, jax.device_put(carry, device)
