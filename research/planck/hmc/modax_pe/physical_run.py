"""Run the physical Planck HMC presets from an ABCMB checkout on one CUDA device.

Use Python 3.12, or pass --install with uv on PATH to prepare an isolated
3.12 environment. The parent uses only the standard library. The GPU sampler
and CPU trajectory analysis run in different processes.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request

if __package__:
    from .endpoint_plan import (
        FIVE_FIELD,
        SPLINE_SKIES,
        TABLE_SKIES,
        EndpointPlan,
        check_frame,
        check_spline,
        frame_option,
        rotation_option,
        spline_option,
    )
else:
    from endpoint_plan import (
        FIVE_FIELD,
        SPLINE_SKIES,
        TABLE_SKIES,
        EndpointPlan,
        check_frame,
        check_spline,
        frame_option,
        rotation_option,
        spline_option,
    )

HERE = Path(__file__).resolve().parent
HMC = HERE.parent
REPO = HMC.parents[2]
ESA = (
    "https://pla.esac.esa.int/pla/aio/product-action?"
    "COSMOLOGY.FILE_ID=COM_Likelihood_Data-baseline_R3.00.tar.gz"
)
ARCHIVE_SHA = "0b73171e3acc671c28184466a45485a2d1c1d93676b832abdfe688c7b04024e6"
PILOT_SHA = "88471351d35904a21029ad4a2e0a0915a3f9e327e6eb4f6a21682e544b8e58d1"
LIKELIHOODS = {
    "hi_l/plik/plik_rd12_HM_v22b_TTTEEE.clik": "85cea323b749c62770bc2e3d2b4023170ef1f21e69e46be38e06e26a6003646d",
    "low_l/commander/commander_dx12_v3_2_29.clik": "1c31b4b0b5f805c2d857f5bfd9917ce5106703dda8e4c847a789465f8566f6fa",
    "low_l/simall/simall_100x143_offlike5_EE_Aplanck_B.clik": "af37a503830e9b8c2174f0ce7b69f7041af01d0e76dd3dd64a94449c87b51c33",
}
SEEDS = dict(
    two=377819,
    one=776332,
    nested=621487,
    optimized=513289,
    core=970301,
    optical=199759,
    response=876253,
    direct=821379,
)


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify_data(data):
    for name, wanted in LIKELIHOODS.items():
        folder = data / "baseline" / "plc_3.0" / name
        h = hashlib.sha256()
        for f in sorted(folder.rglob("*")):
            if f.is_file():
                h.update(f.relative_to(folder).as_posix().encode() + b"\0")
                h.update(bytes.fromhex(digest(f)))
        if h.hexdigest() != wanted:
            raise ValueError(f"Missing or changed Planck component {folder}")


def data_directory(work, data, archive):
    if data is not None:
        verify_data(data)
        return data
    target = work / "data"
    if target.exists():
        if archive is not None and digest(archive) != ARCHIVE_SHA:
            raise ValueError("Unexpected ESA baseline archive checksum")
        verify_data(target)
        return target
    with tempfile.TemporaryDirectory(dir=work) as temp:
        if archive is None:
            archive = Path(temp) / "baseline.tar.gz"
            with urllib.request.urlopen(ESA, timeout=120) as src, archive.open("wb") as dst:
                shutil.copyfileobj(src, dst)
        if digest(archive) != ARCHIVE_SHA:
            raise ValueError("Unexpected ESA baseline archive checksum")
        extracted = Path(temp) / "data"
        with tarfile.open(archive, "r:gz") as src:
            src.extractall(extracted, filter="data")
        verify_data(extracted)
        extracted.rename(target)
    return target


def flags(name, blocks, seed=None):
    if blocks < 1:
        raise ValueError("At least one block required")
    seed = SEEDS[name] if seed is None else seed
    if not 0 <= seed < 2**32:
        raise ValueError("Expected an unsigned 32-bit seed")
    common = f"--block 8 --blocks {blocks}"
    if name == "direct":
        return (
            f"--selected-saves --chains 8 {common} --steps 3 --dt .40 --seed {seed} "
            "--wave-tiles 1 --early-system --atomic-rates --host-workers 2 --endpoint-sky packed "
            "--merge-saves --lowe-secant --angular-response --column-pullback --foreground 512"
        ).split()
    # The outer script must see the kernel switches in build order.
    build = "--split --selected-saves"
    if name in ("optimized", "core", "response"):
        build += " --stage-storage --source-window --directed"
    if name == "optical":
        build += " --stage-storage --directed"
    orbit = {
        "two": "--steps 2 --dt .58",
        "one": "--steps 1 --dt 1.16 --inner-steps 1",
        "nested": "--steps 1 --dt 1.16 --inner-steps 4",
        "optimized": "--steps 1 --dt 1.16 --inner-steps 4",
        "core": "--steps 1 --dt 1.5707963267948966 --separate-foreground",
        "response": "--steps 1 --dt 1.5707963267948966 --separate-foreground",
        "optical": "--steps 1 --dt 1.5707963267948966 --separate-foreground --tau-kick",
    }[name]
    schedule = (
        "--pilot-kicks --prefetch" if name == "response" else "--grid-kicks --prefetch --interleave"
    )
    pullback = "--group-pullback " if name in ("two", "one") else ""
    return (
        f"{build} --chains 16 {common} {orbit} --seed {seed} "
        "--wave-tiles 1 --projection shared --width 2 --groups 0 --host-workers 2 "
        "--lowe-secant --early-system --late-tau --force-cells 4 --saha-panels "
        "--radial-families 2 --bounded-sky --limber-blocks --angular-response "
        f"--endpoint-sky packed --chain-groups 4 {pullback}--modax-endpoint --merge-saves "
        f"--join-values --foreground 512 {schedule} "
        "--wave-precision float32 --reduce-waves"
    ).split()


def environment(work, install, device):
    python = Path(sys.executable)
    if install:
        folder = work / "env"
        python = folder / "bin/python"
        if not python.exists():
            subprocess.run(["uv", "venv", "--python", "3.12", folder], check=True)
        subprocess.run(
            ["uv", "pip", "install", "--python", python, "-r", HERE / "cu13.txt", REPO],
            check=True,
        )
        subprocess.run(["uv", "pip", "check", "--python", python], check=True)
    site = subprocess.check_output(
        [python, "-c", "import site; print(site.getsitepackages()[0])"],
        text=True,
    ).strip()
    cuda = Path(site) / "nvidia"
    env = dict(os.environ)
    env.pop("CLIPY_NOJAX", None)
    env.update(
        TZ="UTC",
        # Matplotlib reads MPLBACKEND before a plotting module can call use().
        # A notebook's inline backend need not exist in the pinned child env.
        MPLBACKEND="Agg",
        CUDA_VISIBLE_DEVICES=str(device),
        JAX_ENABLE_X64="true",
        MODAX_TARGET="cuda",
        JAX_PLATFORMS="cuda,cpu",
        XLA_PYTHON_CLIENT_PREALLOCATE="false",
        PYTHONPATH=os.pathsep.join(map(str, (REPO, HMC.parent, HMC, HMC / "reference"))),
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
    )
    if (cuda / "cu13").is_dir():
        env["CUDA_HOME"] = str(cuda / "cu13")
        libs = [str(x) for x in sorted(cuda.glob("**/lib")) if x.is_dir()]
        env["LD_LIBRARY_PATH"] = os.pathsep.join(
            libs + ([env["LD_LIBRARY_PATH"]] if env.get("LD_LIBRARY_PATH") else [])
        )
    env["PATH"] = os.pathsep.join([str(python.parent), str(cuda / "cu13/bin"), env["PATH"]])
    return env


def monitor(work, env, device, command):
    out = work / "out"
    smi = ["nvidia-smi", "-i", str(device), "--format=csv"]
    with (work / "gpu.txt").open("w") as f:
        subprocess.run(
            smi + ["--query-gpu=uuid,name,driver_version,memory.total"],
            check=True,
            stdout=f,
            env=env,
        )
    header, row = (work / "gpu.txt").read_text().splitlines()
    uuid = row.split(",")[0].strip()
    if not header.startswith("uuid") or not uuid.startswith("GPU-"):
        raise ValueError("Expected one full CUDA device with a UUID")
    # Board numbering can differ between CUDA and nvidia-smi.
    env["CUDA_VISIBLE_DEVICES"] = uuid
    # Keep the board model and capacity, without a persistent hardware ID.
    (work / "gpu.txt").write_text(
        "\n".join(line.split(",", 1)[1].strip() for line in (header, row)) + "\n"
    )
    out.mkdir()
    with (out / "gpu_samples.csv").open("w") as f:
        args = smi + [
            "--query-gpu=timestamp,memory.used,utilization.gpu,clocks.sm,clocks.mem",
            "-lms",
            "250",
        ]
        with subprocess.Popen(args, stdout=f, env=env) as samples:
            try:
                subprocess.run(command, cwd=work, env=env, check=True)
                if samples.poll() is not None:
                    raise RuntimeError("Device telemetry ended before the sampler")
            finally:
                if samples.poll() is None:
                    samples.terminate()


def check_saved(work, data, python, env):
    """Recompute the score from every available sky in a separate environment."""
    stream = work / "out/stream"
    files = [
        *sorted(stream.glob("columns_*.npz")),
        stream / "initial.npz",
        *sorted(stream.glob("sky_*.npz")),
        stream / "backward_sky.npz",
    ]
    subprocess.run(
        [python, "-m", "reference.verify_saved", data.resolve(), "same-sky.json", *files],
        env=env,
        cwd=work,
        check=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("schedule", choices=tuple(SEEDS))
    p.add_argument("work", type=Path)
    p.add_argument("--positions", type=Path, required=True, help="384-row CLASS pilot NPZ")
    source = p.add_mutually_exclusive_group()
    source.add_argument(
        "--archive", type=Path, help="Local COM_Likelihood_Data-baseline_R3.00.tar.gz"
    )
    source.add_argument("--data", type=Path, help="Directory containing extracted baseline/")
    p.add_argument("--reference", type=Path, help="CLASS file stem for comparison, without suffix")
    p.add_argument(
        "--cpu-python", type=Path, help="Separate Cobaya environment for rescoring skies"
    )
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--blocks", type=int, default=64)
    p.add_argument("--seed", type=int)
    p.add_argument(
        "--live-band",
        action="store_true",
        help="Use the eight-chain direct schedule with fresh 164-mode physical gradients",
    )
    p.add_argument(
        "--response-optics",
        choices=("packed", "sources"),
        help="Experimental live HMC projection with four transfer columns or five source fields",
    )
    p.add_argument(
        "--drift-queue",
        choices=("apply", "measure"),
        help="Queue the next live thermal solve across drift boundaries",
    )
    p.add_argument(
        "--shared-steps",
        action="store_true",
        help="Apply the growth and phase ceiling to all four live directions",
    )
    p.add_argument(
        "--chains",
        choices=(8, 16, 32, 64),
        type=int,
        help="Default 8 for direct, 16 for split. Use --live-band for 16 or 32 direct chains",
    )
    p.add_argument("--pilot-bank", type=Path, help="Trusted response derivative file")
    p.add_argument("--bank-sha256", help="Expected digest of the derivative file")
    p.add_argument(
        "--sweep-limber",
        action="store_true",
        help="Use a time sweep for the potential and all live gradient directions",
    )
    p.add_argument(
        "--adaptive-followers",
        action="store_true",
        help="Release the pre-fluid ceiling for the three response copies",
    )
    p.add_argument(
        "--passive-tau",
        choices=("apply", "measure"),
        help="Skip homogeneous optical-depth directions on an anchored physical orbit",
    )
    p.add_argument(
        "--common-grid",
        action="store_true",
        help="Rescaled high-wave quadrature, native long waves and per-row moving fallback",
    )
    p.add_argument(
        "--foreground-means",
        action="store_true",
        help="Save symmetrized means for the 18 Plik foreground amplitudes with --multiple-try",
    )
    p.add_argument(
        "--multiple-try",
        action="store_true",
        help="Use the whole independent Plik candidate pool and its reverse MH correction",
    )
    p.add_argument(
        "--phase-precision",
        choices=("dss", "sss"),
        help="Experimental ODE precision by regime (pre-fluid, fluid, streaming). Changes the numerical target.",
    )
    p.add_argument(
        "--single-tables",
        action="store_true",
        help="Use FP32 radial tables and products at common-grid endpoints only",
    )
    p.add_argument(
        "--pipeline-blocks",
        choices=("apply", "measure"),
        help="Overlap the first thermal group with the previous block, or measure in ABBA order",
    )
    p.add_argument(
        "--pipeline-rounds",
        choices=("apply", "measure"),
        nargs="?",
        const="apply",
        help="Overlap backgrounds across rounds in a two-group response run",
    )
    p.add_argument(
        "--linear-response",
        action="store_true",
        help="Add position-dependent terms to the fixed pilot pullback",
    )
    width = p.add_mutually_exclusive_group()
    width.add_argument(
        "--wide-endpoint",
        dest="endpoint_rows",
        action="store_const",
        const=16,
        help="Alias for --endpoint-rows 16",
    )
    width.add_argument(
        "--endpoint-rows",
        type=int,
        choices=(8, 16, 32),
        help="Number of cosmologies in one perturbation launch with a frozen bank (default 8)",
    )
    p.add_argument(
        "--endpoint-sky",
        choices=(
            "packed",
            "inverse",
            "ordered",
            "crossing",
            "medium",
            "short",
            "spin",
            "ordered-factored",
            "ordered-separate",
            "ordered-fused",
            "ordered-sweep",
            *SPLINE_SKIES,
        ),
        default="packed",
        help="Full FP64 moving projection for acceptance",
    )
    p.add_argument("--resume-from", type=Path)
    p.add_argument("--install", action="store_true", help="Install the lock into WORK/env with uv")
    p.add_argument(
        "--prepare-only", action="store_true", help="Check inputs and write commands only"
    )
    spline_option(p)
    frame_option(p)
    rotation_option(p)
    p.add_argument(
        "--bounded-build",
        action="store_true",
        help="Release pilot and preflight compiler state before running live split chains",
    )
    args = p.parse_args()
    if args.pipeline_blocks and args.pipeline_rounds != "apply":
        p.error("Use --pipeline-rounds apply for previews across checkpoints")
    if args.bounded_build and args.schedule in ("direct", "response"):
        p.error("Use --bounded-build with a live split schedule")
    check_spline(p, args)
    check_frame(p, args)
    if args.drift_queue and (not args.live_band or args.chains not in (16, 32)):
        p.error("Use --drift-queue with --live-band and 16 or 32 chains")
    if args.response_optics and not args.live_band:
        p.error("Use --response-optics with --live-band")
    if args.shared_steps and not args.live_band:
        p.error("Use --shared-steps with --live-band")
    if args.live_band and (
        args.schedule != "direct"
        or args.endpoint_sky != "packed"
        or args.primary_spline
        or args.multiple_try
        or args.foreground_means
    ):
        p.error("Use --live-band with direct and its standard foreground and projection options")
    work = args.work.resolve()
    if (work / "out").exists() or (work / "analysis").exists():
        p.error("Use an unused run directory, including for a continuation")
    if args.device < 0 or args.blocks < 1:
        p.error("Use a nonnegative board index and positive block count")
    if args.cpu_python is not None:
        args.cpu_python = args.cpu_python.absolute()  # Retain the interpreter symlink in a venv.
        if not args.cpu_python.is_file() or not os.access(args.cpu_python, os.X_OK):
            p.error("Pass the executable Python in the Cobaya reference environment")
    if digest(args.positions) != PILOT_SHA:
        p.error("Use the reported CLASS pilot bank. For a different bank use suite.sh directly")
    if (
        args.adaptive_followers or (args.passive_tau and not args.live_band)
    ) and args.schedule not in ("optimized", "core"):
        p.error("Choose an anchored four-direction integration for response controls")
    if args.sweep_limber and args.schedule not in ("one", "two", "nested", "optimized", "core"):
        p.error("Choose a live four-direction physical response with --sweep-limber")
    if args.linear_response and args.schedule != "response":
        p.error("Use the response schedule with --linear-response")
    if args.endpoint_rows and args.pilot_bank is None:
        p.error("An explicit endpoint width requires a frozen response bank")
    if (args.pilot_bank is None) != (args.bank_sha256 is None):
        p.error("Provide both --pilot-bank and --bank-sha256")
    if args.pilot_bank is not None and (
        args.schedule != "response" or args.bank_sha256 != digest(args.pilot_bank)
    ):
        p.error("Use the response preset with a verified derivative file")
    default_chains = 8 if args.schedule == "direct" else 16
    chains = args.chains if args.chains is not None else default_chains
    plan = None
    if args.pilot_bank is not None:
        try:
            plan = EndpointPlan(chains, args.endpoint_rows or 8)
            plan.validate(
                rolling=bool(args.pipeline_rounds),
                prefetch=plan.batches > 1,
                common=args.common_grid,
                evolution=args.evolution_profile,
            )
        except ValueError as exc:
            p.error(str(exc))
    elif args.live_band:
        if chains not in (8, 16, 32):
            p.error("Live physical groups support 8, 16 or 32 chains")
        if args.passive_tau == "measure" and chains == 8:
            p.error("Measure passive optical depth on two or four live groups")
    elif chains != default_chains:
        p.error("Changing the population requires the live band or a verified response bank")
    if args.measure_width and not (
        plan and plan.rows == 32 and args.evolution_profile in FIVE_FIELD
    ):
        p.error("Use --measure-width for a five-field profile with --endpoint-rows 32")
    if args.phase_precision and not (
        args.pilot_bank is not None
        and args.common_grid
        and args.single_tables
        and args.endpoint_sky in TABLE_SKIES
        and (plan.rows == 16 or (plan.rows == 32 and args.evolution_profile in FIVE_FIELD))
    ):
        p.error(
            "Phase trials need a pilot bank, 16-row or five-field 32-row endpoints "
            "and ordered compact FP32 tables"
        )
    if args.single_tables and not args.common_grid:
        p.error("--single-tables requires --common-grid")
    if args.common_grid and (
        args.pilot_bank is None or not args.endpoint_sky.startswith("ordered-")
    ):
        p.error(
            "The alternate quadrature requires a verified pilot bank and an ordered angular method"
        )
    if args.pipeline_rounds and plan is None:
        p.error("Use two physical groups with a verified derivative bank for --pipeline-rounds")
    work.mkdir(parents=True, exist_ok=True)
    data = data_directory(work, args.data, args.archive)
    command = [
        "bash",
        str(HERE / "suite.sh"),
        str(data.resolve()),
        str(work),
        "stream",
        str(args.positions.resolve()),
        *flags(args.schedule, args.blocks, args.seed),
    ]
    if args.live_band:
        # The suite owns the physical flags, overlay and CUDA prebuild. Read the
        # trajectory and random stream from the same recipe as the FP64 arm.
        selected = ("--steps", "--dt", "--seed", "--blocks", "--block")
        trajectory = [(f, command[command.index(f) + 1]) for f in selected]
        command[4] = "band-hmc"
        command[6:] = [s for pair in trajectory for s in pair]
        if args.live_rotation:
            command[command.index("--steps") + 1] = "1"
            command[command.index("--dt") + 1] = "1.5707963267948966"
            command.append("--live-rotation")
        if args.response_optics:
            command.extend(["--response-optics", args.response_optics])
        if args.drift_queue:
            command.extend(["--drift-queue", args.drift_queue])
        if args.shared_steps:
            command.append("--shared-steps")
        if args.thermal_rodas:
            command.extend(["--thermal-rodas", args.thermal_rodas])
        if chains != 8:
            command.extend(["--chains", str(chains)])
    else:
        command[command.index("--endpoint-sky") + 1] = args.endpoint_sky
    if args.bounded_build:
        command.append("--bounded-build")
    if args.primary_spline:
        command.extend(["--primary-spline", args.primary_spline])
    if args.sweep_limber:
        command.append("--sweep-limber")
    if args.adaptive_followers:
        command[command.index("--source-window")] = "--adaptive-followers"
    if args.passive_tau:
        command.extend(["--passive-tau", args.passive_tau])
    if args.linear_response:
        command.append("--linear-response")
    if args.foreground_means and not args.multiple_try:
        raise ValueError("Use --foreground-means with --multiple-try")
    if args.multiple_try:
        command.append("--multiple-try")
    if args.foreground_means:
        command.append("--foreground-means")
    if args.common_grid:
        command.append("--common-grid")
        if args.panel_opacity:
            command.append("--panel-opacity")
        if args.thermal_lu:
            command.append("--thermal-lu")
        if getattr(args, "thermal_batches", False):
            command.append("--thermal-batches")
        if getattr(args, "thermal_rodas", False):
            command.append("--thermal-rodas")
            if args.thermal_rodas in ("hydrogen", "binary"):
                command.append(args.thermal_rodas)
        if args.single_tables:
            command.append("--single-tables")
        if args.fp32_source_products:
            command.append("--fp32-source-products")
        if args.projection_profile:
            command.extend(["--projection-profile", args.projection_profile])
        elif args.time_panels:
            command.append("--time-panels")
        if args.evolution_profile:
            command.extend(["--evolution-profile", args.evolution_profile])
        if getattr(args, "lens_residual", None) is not None:
            command.extend(["--lens-residual", str(args.lens_residual)])
    if args.phase_precision:
        # A frozen response has no live derivative kernel. Build the nominal
        # value-only source for both precisions, never the force overlay.
        for flag in ("--stage-storage", "--source-window", "--directed"):
            command.remove(flag)
        command.extend(["--phase-precision", args.phase_precision])
    if args.pipeline_rounds:
        command.extend(["--pipeline-rounds", args.pipeline_rounds])
    if args.pipeline_blocks:
        command.extend(["--pipeline-blocks", args.pipeline_blocks])
    if args.measure_width:
        command.append("--measure-width")
    if args.warm_frame:
        command.extend(["--warm-frame", str(args.warm_frame)])
    if args.pilot_bank is not None:
        # The split engine joins two force groups for each physical endpoint.
        groups = plan.groups
        command[command.index("--chains") + 1] = str(chains)
        command[command.index("--chain-groups") + 1] = str(groups)
        if groups == 2:
            command.remove("--prefetch")
        command += [
            "--pilot-bank",
            str(args.pilot_bank.resolve()),
            "--bank-sha256",
            args.bank_sha256,
        ]
    if args.resume_from:
        command += ["--resume-from", str(args.resume_from.resolve(strict=True))]
    analyze = ["python", "-m", "modax_pe.stream_analysis", "out", "analysis"]
    if args.reference:
        for suffix in (".npz", ".json"):
            args.reference.with_suffix(suffix).resolve(strict=True)
        analyze.append(str(args.reference.resolve()))
    record = dict(
        preset="live164" if args.live_band else args.schedule,
        physical_device=args.device,
        sampler=command,
        analyze=analyze,
        sha256=dict(data=LIKELIHOODS, pilot=PILOT_SHA, lock=digest(HERE / "cu13.txt")),
    )
    if args.pilot_bank is not None:
        record["sha256"]["pilot_bank"] = args.bank_sha256
    (work / "invocation.json").write_text(json.dumps(record, indent=2) + "\n")
    print(shlex.join(command), flush=True)
    if args.prepare_only:
        return
    env = environment(work, args.install, args.device)
    monitor(work, env, args.device, command)
    if args.cpu_python:
        cpu_env = dict(
            os.environ,
            CLIPY_NOJAX="1",
            OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            CUDA_VISIBLE_DEVICES="",
            PYTHONPATH=env["PYTHONPATH"],
        )
        check_saved(work, data, args.cpu_python, cpu_env)
    if args.blocks < 3:
        print("Short diagnostic. Use more blocks for sampling statistics.")
        return
    env.update(JAX_PLATFORMS="cpu", MODAX_TARGET="cpu", CUDA_VISIBLE_DEVICES="")
    subprocess.run(analyze, env=env, cwd=work, check=True)
    if args.live_rotation and args.warm_frame:
        # Replay every proposal in a CPU process. Only the already requested
        # reverse block needs to have called the physical solver again.
        subprocess.run(
            ["python", "-m", "modax_pe.endpoint_balance", "analysis/endpoint-balance.json",
             "out/stream"],
            env=env,
            cwd=work,
            check=True,
        )


if __name__ == "__main__":
    main()
