"""Compile both value readers for SM75 and inspect their images without GPU execution."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from .interval_code import inspect_image


def inspect(out):
    import modax
    import modax._sensitivity as sensitivity
    from modax._solve import make_generated_kernel, solver_argtypes
    import numba_cuda_mlir.tools as tools
    from .evolution import Options
    from .reader import launch_plan
    from .step_limit import describe

    info = describe()
    if modax.target != "cuda" or not info.get("physical_sources"):
        raise ValueError("Use the CUDA target and the isolated physical source overlay")
    modax.set_precision("double")
    config = Options(compact=True, early_system=True, drop_frozen=True)
    report = dict(kernel=info, architecture="sm_75", precision=modax.precision, images=[])
    with (
        patch.object(tools, "_cached_cc", (7, 5)),
        patch.object(sensitivity, "compile_target", lambda: (7, 5)),
    ):
        for phase in (0, 2, 3):
            for direct in (True, False):
                start = perf_counter()
                system, opts, _, _, params = launch_plan(config, 0, phase, physical_sources=direct)
                kernel, threads = make_generated_kernel(system, params, opts)
                meta = kernel.compile(tuple(solver_argtypes(True, False))).cres.metadata
                stats = inspect_image(meta["cubin"])
                data = dict(
                    phase=phase,
                    physical_sources=direct,
                    parameters=params,
                    outputs=system.n_hook,
                    threads=int(threads),
                    cache_hits=int(sum(kernel.stats.cache_hits.values())),
                    cache_misses=int(sum(kernel.stats.cache_misses.values())),
                    elapsed_s=perf_counter() - start,
                    **stats,
                )
                print(data, flush=True)
                report["images"].append(data)
                out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    inspect(p.parse_args().out)
