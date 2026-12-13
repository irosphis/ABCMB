"""Inspect the CPU scatter layout for the 500-output example without a timing run."""

import json
import math
import re

import diffrax
import jax

from abcmb.utils.indexed_save import IndexedForwardMode
from write_cost import compiled, inputs


def describe(executable, total):
    # Restrict to full-sized tangent arrays, avoiding the primal table and
    # the much smaller transposes in interpolation and Runge-Kutta stages.
    operations = []
    for line in executable.as_text().splitlines():
        result = re.search(r" = f64\[([\d,]+)\]\{[\d,]+\} (transpose|copy|scatter)\(", line)
        if not result or math.prod(map(int, result[1].split(","))) != total:
            continue
        op = dict(operation=result[2], shape=result[1])
        if result[2] == "scatter":
            axes = re.search(r"scatter_dims_to_operand_dims=\{([\d,]+)\}", line)
            if not axes:
                raise ValueError("Check the HLO scatter format")
            op["indexed_axes"] = axes[1]
        operations.append(op)
    if not any(r["operation"] == "scatter" for r in operations):
        raise ValueError("Could not identify a full-size scatter in optimized HLO")
    return operations


def main():
    assert jax.default_backend() == "cpu" and jax.config.x64_enabled
    count = 500
    args = inputs()
    report = dict(jax=jax.__version__, backend=jax.default_backend())
    for key, cls in (("standard", diffrax.ForwardMode), ("indexed", IndexedForwardMode)):
        report[key] = describe(compiled(cls, count, args), args[-1].size * count)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
