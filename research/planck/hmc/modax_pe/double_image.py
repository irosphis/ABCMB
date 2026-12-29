"""Compile value-only modax kernels in a fresh FP64 process.

No JAX array crosses this process boundary. The caller owns a temporary
directory. It consumes the compiled code once in the same GPU job.
"""

import argparse
import hashlib
import json
from pathlib import Path
import time

PHASES = ("early", 2, 3)


def dimensions(phase):
    from .frozen import layout
    from .hierarchy import KEEP

    if phase not in PHASES:
        raise ValueError("Expected one of the three reduced systems")
    basis = layout(phase, True)
    selected = [basis.active.index(i) for i in KEEP if i in basis.active]
    return dict(n=len(basis.active), params=9 + len(basis.frozen), outputs=selected)


def compile_value(phase, directory):
    """Use the standard compiler, method, sparse layout and launch ABI."""
    import modax
    from modax._solve import make_generated_kernel, solver_argtypes
    from modax._numba_common import solver_input_kinds
    from modax._jax_numba_custom_call import target_kernel

    from .reader import _specialization

    if modax.target != "cuda" or modax.precision != "double":
        raise RuntimeError("An isolated FP64 CUDA compiler is required")
    size = dimensions(phase)
    start = time.perf_counter()
    system, options = _specialization(0, False, True, "fp64", True, phase)
    if (
        options.spec is not None
        or options.save_history
        or system.outputs is not None
        or list(system.save_states) != size["outputs"]
    ):
        raise ValueError("Unexpected compiled value layout")
    kernel, block = make_generated_kernel(system, size["params"], options)
    args = solver_argtypes(True, False)
    metadata = target_kernel(kernel).compile(tuple(args)).cres.metadata
    image = metadata["cubin"]
    (directory / f"{phase}.cubin").write_bytes(image)
    return dict(
        **size,
        phase=phase,
        block=int(block),
        entry=metadata["func_name"],
        input_kinds=list(solver_input_kinds(True)),
        sha256=hashlib.sha256(image).hexdigest(),
        size_bytes=len(image),
        compile_s=time.perf_counter() - start,
    )


def export(directory):
    import modax
    from modax._jax_numba_custom_call import compile_target
    from .step_limit import describe

    modax.set_precision("double")
    overlay = describe()
    if (
        overlay["max_step"] != 0.03
        or overlay.get("saves") != "selection"
        or set(overlay) != {"source_sha256", "max_step", "saves"}
    ):
        raise ValueError("Use the original ceiling and selected saves only for the FP64 target")
    result = dict(
        precision=modax.precision,
        compiler_target=list(compile_target()),
        kernel=overlay,
        images=[],
    )
    for phase in PHASES:
        record = compile_value(phase, directory)
        print("FP64 compile", phase, record["compile_s"], record["size_bytes"], flush=True)
        result["images"].append(record)
    (directory / "metadata.json").write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    export(**vars(parser.parse_args()))
