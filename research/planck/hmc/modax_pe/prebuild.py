"""Stage one content-keyed modax kernel family in a short-lived compiler process."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import time


def variants():
    """Use the same unrolled compact equations and direction assignment as the paired run."""
    from .evolution import Options
    from .regime_cost import ordering_options

    config = Options(
        compact=True,
        drop_frozen=True,
        scan_phases=True,
        early_system=True,
        lu="fp32",
        max_directions_per_thread=1,
        split_quotients=True,
    )
    return {"value": (config, 0)} | {
        key: (v, 4) for key, v in ordering_options(config, storage=True).items()
    }


def configuration(label, source):
    """The deployed SSS value reader uses the unmodified selected-save overlay."""
    if label == "endpoint-sss":
        from .evolution import Options

        if source != dict(
            source_sha256="0a95384a5a8fc494957bd361eec1f17f88fe1f0181d7ff799279fc10e0892581",
            max_step=0.03,
            saves="selection",
        ):
            raise ValueError("Use the nominal selected-save overlay for SSS")
        return Options(
            compact=True,
            early_system=True,
            drop_frozen=True,
            scan_phases=True,
            lu="fp32",
            split_quotients=True,
        ), 0
    if (
        source.get("max_step") != 0.03
        or source.get("saves") != "selection"
        or any(source.get(k) != "probe" for k in ("ordering", "stage_storage", "ceiling_scope"))
    ):
        raise ValueError("Use the isolated ordering and stage-storage overlay")
    if label == "horizon":
        return variants()["together"]
    if label == "reuse-padding":
        if source.get("padded_outputs") != "probe":
            raise ValueError("Use the tagged repeated-output overlay")
        return variants()["together"]
    if label in ("shared", "lanes"):
        if label == "lanes" and source.get("lane_saves") != 8:
            raise ValueError("Use the tagged lane-save overlay")
        from .growth_guard import settings

        if source.get("shared_steps") != settings():
            raise ValueError("Use the tagged shared-step overlay")
        return variants()["together"]
    return variants()[label]


def compile_family(label):
    """Release compiler and LLVM state between variants. Keep the library's own cache ABI."""
    import modax
    from modax._jax_numba_custom_call import compile_target, target_kernel
    from modax._solve import make_generated_kernel, solver_argtypes

    from .reader import launch_plan
    from .step_limit import describe

    if (
        modax.target != "cuda"
        or os.environ.get("ABCMB_MODAX_CACHE") != "1"
        or not os.environ.get("NUMBA_CACHE_DIR")
    ):
        raise RuntimeError("Use the CUDA modax compiler with an explicit private kernel cache")
    modax.set_precision("single")
    source = describe()
    config, directions = configuration(label, source)
    start = time.perf_counter()
    data = dict(
        variant=label,
        kernel=source,
        precision=modax.precision,
        target=list(compile_target()),
        images=[],
    )
    # UFA changes a gate within the early block. Both calls have one executable.
    phases = ("horizon",) if label == "horizon" else (0, 2, 3)
    for phase in phases:
        tick = time.perf_counter()
        system, options, copies, width, params = launch_plan(
            config,
            directions,
            phase,
            shared_steps=label in ("shared", "lanes"),
            lane_output=label == "lanes",
            reuse_padding=label == "reuse-padding",
        )
        if not options.cache or system.outputs is not None or width != int(bool(directions)):
            raise ValueError("Unexpected trajectory reader for this cache")
        kernel, block = make_generated_kernel(system, params, options)
        dispatcher = target_kernel(kernel)
        meta = dispatcher.compile(tuple(solver_argtypes(True, False))).cres.metadata
        cube = meta["cubin"]
        data["images"].append(
            dict(
                phase=phase,
                states=int(system.n),
                params=int(params),
                copies=int(copies),
                threads=int(block),
                sha256=hashlib.sha256(cube).hexdigest(),
                size_bytes=len(cube),
                cache_hits=int(sum(dispatcher.stats.cache_hits.values())),
                cache_misses=int(sum(dispatcher.stats.cache_misses.values())),
                elapsed_s=time.perf_counter() - tick,
            )
        )
    data["elapsed_s"] = time.perf_counter() - start
    data["max_rss_KiB"] = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return data


def offline_sm75(label):
    """Build an SM75 image on a CPU host with the CUDA compiler toolchain."""
    from unittest.mock import patch

    import modax._sensitivity as sensitivity
    import numba_cuda_mlir.tools as tools

    with (
        patch.object(tools, "_cached_cc", (7, 5)),
        patch.object(sensitivity, "compile_target", lambda: (7, 5)),
    ):
        return compile_family(label)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("variant")
    cli.add_argument("output", type=Path)
    cli.add_argument("--offline-sm75", action="store_true")
    args = cli.parse_args()
    result = (offline_sm75 if args.offline_sm75 else compile_family)(args.variant)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(
        "Staged",
        args.variant,
        result["elapsed_s"],
        result["max_rss_KiB"],
        [r["cache_hits"] for r in result["images"]],
        flush=True,
    )
