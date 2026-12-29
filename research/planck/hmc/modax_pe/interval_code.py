"""Offline SM75 code-size and stack inspection for one early tangent interval.

Run in a fresh CUDA-target process. This command does not execute the GPU
kernel. It uses nvdisasm and cuobjdump from the CUDA toolkit on PATH.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile
from time import perf_counter
from unittest.mock import patch


def inspect_image(image):
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "interval.cubin"
        path.write_bytes(image)
        resource = subprocess.check_output(["cuobjdump", "-res-usage", str(path)], text=True)
        program = subprocess.check_output(["nvdisasm", "-c", "-ndf", str(path)], text=True)
    m = re.search(r"REG:(\d+) STACK:(\d+)", resource)
    if not m:
        raise ValueError("Missing CUDA resource record")
    registers, stack = map(int, m.groups())
    # Count instructions with an address. Omit relocation annotations,
    # labels, constant sections and the second half of a hex encoding.
    ops = Counter(re.findall(r"/\*[a-f0-9]{4,}\*/\s+(?:@!?(?:U?P\d+)\s+)?([A-Z0-9]+)", program))
    if not ops["LDL"] or not ops["STL"]:
        raise ValueError("Missing local-memory instructions")
    return dict(
        instructions=sum(ops.values()),
        local_access=ops["LDL"] + ops["STL"],
        loads=ops["LDL"],
        stores=ops["STL"],
        ffma=ops["FFMA"],
        f32_mul=ops["FMUL"],
        registers=registers,
        stack_bytes=stack,
        cubin_bytes=len(image),
        cubin_sha256=hashlib.sha256(image).hexdigest(),
    )


def compile_interval(mode):
    import modax
    import modax._sensitivity as sensitivity
    from modax._solve import make_generated_kernel, solver_argtypes
    import numba_cuda_mlir.tools as tools

    from .step_limit import describe

    if modax.target != "cuda":
        raise ValueError("Set MODAX_TARGET=cuda before importing modax")
    info = describe()
    direct = info.get("jacobian") == "abcmb_affine"
    rolled = info.get("stages") == "rolled"
    coupled = info.get("coupling") == "early_channels"
    if (
        info["max_step"] != 0.03
        or (mode != "coloured") != direct
        or (mode in ("rolled", "coupled")) != rolled
        or (mode == "coupled") != coupled
    ):
        raise ValueError("Use the appropriate isolated step_limit build")
    modax.set_precision("single")
    from .reader import _specialization
    from .frozen import layout

    loop = mode in ("selector", "rolled", "coupled")
    # Compile for a specific architecture without probing an installed board.
    with (
        patch.object(tools, "_cached_cc", (7, 5)),
        patch.object(sensitivity, "compile_target", lambda: (7, 5)),
    ):
        start = perf_counter()
        system, opts = _specialization(1, loop, not loop, "fp32", True, "early", True, "log", False)
        params = 2 * (9 + len(layout("early", True, True).frozen))
        kernel, threads = make_generated_kernel(system, params, opts)
        result = kernel.compile(tuple(solver_argtypes(True, False))).cres
        elapsed = perf_counter() - start
    record = inspect_image(result.metadata["cubin"])
    return dict(mode=mode, threads=int(threads), kernel=info, elapsed_s=elapsed, **record)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("coloured", "direct", "selector", "rolled", "coupled"))
    p.add_argument("output", type=Path)
    args = p.parse_args()
    data = compile_interval(args.mode)
    args.output.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")
    print(data)
