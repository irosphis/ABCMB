"""Count the symbolic work of the two compiled hierarchies without timing a trajectory."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np

from .frozen import layout, thread_limit
from .groups import sizes
from .hierarchy import PATTERN


def mask(n, coordinates):
    """Turn DISCO's row/column pairs into the square pattern expected by this counter."""
    ij = np.asarray(coordinates)
    if (
        ij.ndim != 2
        or ij.shape[1] != 2
        or ij.dtype.kind not in "iu"
        or not (0 <= ij.min() <= ij.max() < n)
    ):
        raise ValueError("Invalid row and column coordinates")
    matrix = np.zeros((n, n), bool)
    matrix[tuple(ij.T)] = True
    if matrix.sum() != len(ij):
        raise ValueError("Duplicate dependency")
    return matrix


def work(matrix, directions_per_thread):
    from modax._sparse_direct import analyse, compressed_jacobian
    from modax._sparsity import normalize_sparsity

    n = len(matrix)
    if matrix.shape != (n, n) or matrix.dtype != np.bool_ or directions_per_thread not in (1, 2, 4):
        raise ValueError("Require a square boolean Jacobian and an exact partition of four seeds")
    p = normalize_sparsity(matrix, n)
    lu = analyse(p, "amd")
    jac = compressed_jacobian(p, lu)
    # Use one solve for the primal and one per tangent per Rodas5P stage.
    copies = 4 // directions_per_thread
    return dict(
        states=n,
        entries=int(matrix.sum()),
        colours=jac.n_colours,
        factor_entries=lu.nnz,
        off_diagonal=lu.nnz - n,
        directions_per_thread=directions_per_thread,
        copies=copies,
        joint_stage_solves=8 * (4 + copies),
        joint_triangular_terms=8 * (4 + copies) * (lu.nnz - n),
    )


def report():
    from disco_reference import MODEL, LineOfSightSources
    from discoeb.solver._kernel import MAX_SENSITIVITY_STATE, joint_kernel

    packages = {k: version(k) for k in ("modax-solvers", "disco-eb", "disco-cmb")}
    if packages != {
        "modax-solvers": "0.9.0",
        "disco-eb": "2.7.0",
        "disco-cmb": "1.1.0",
    }:
        raise RuntimeError("The structural comparison refers to the pinned kernels")
    _, kernels = joint_kernel(MODEL, (LineOfSightSources,))
    width = max(1, MAX_SENSITIVITY_STATE // kernels.n - 1)
    early = layout("early", True)
    p = mask(kernels.n, kernels.sparsity)

    def budgeted(key):
        limit = thread_limit(key, True, None, MAX_SENSITIVITY_STATE)
        _, count = sizes(4, limit)
        return work(layout(key, True).pattern, count)

    return dict(
        packages=packages,
        disco_outputs=list(LineOfSightSources.keep),
        disco_published=list(kernels.output_names),
        sensitivity_budget=MAX_SENSITIVITY_STATE,
        budgeted=dict(early=budgeted("early"), fluid=budgeted(2), streaming=budgeted(3)),
        matrix=dict(
            disco=work(p, width),
            abcmb_union=work(PATTERN, 1),
            abcmb_early=work(early.pattern, 1),
            abcmb_fluid=work(layout(2, True).pattern, 1),
            abcmb_streaming=work(layout(3, True).pattern, 1),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    results = report()
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    for name, value in results["matrix"].items():
        print(name, value)
