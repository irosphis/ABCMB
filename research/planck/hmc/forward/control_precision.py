"""Independent diagnostic only. Run in a fresh process after the DISCO reference."""
from pathlib import Path
import sys
import numpy as np
import modax
import trial_counts as counts


def double():
    if modax.precision != "double":
        raise RuntimeError("The double-precision control requires a fresh process")
    return modax


def prior_grid():
    with np.load(Path(sys.argv[2]).parent/"disco"/"reference.npz") as f:
        return f["k"], f["a"]


if __name__ == "__main__":
    # disco-eb 2.7.0 uses two imports of the same precision-setting helper.
    # Leave the model, hooks, error weights and solver configuration unchanged.
    if counts.kernel.modax is not counts.solver.modax:
        raise RuntimeError("Unexpected solver entry point")
    counts.kernel.modax = counts.solver.modax = double
    counts.reference_grid = prior_grid
    print("Independent diagnostic with modax", double().precision, flush=True)
    counts.main()
    print("Completed with modax", double().precision, flush=True)
