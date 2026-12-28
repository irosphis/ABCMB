"""Storage layout for the built-in scalar perturbation output table."""

import numpy as np

from .fixediter_kvaerno5 import multipole_tails


def moment_layout(fluids, specs):
    """Return the exact history columns and the associated output readers.

    Only the table readout sees these shortened strides. The ODE, step
    controller, dense interpolant and Jacobian still use every multipole.
    All non-hierarchy entries, including the three EFA corrections, stay
    in the same relative order. Unknown species must opt out.
    """
    tails = multipole_tails(fluids)
    if not tails:
        raise ValueError("compact_history requires the standard scalar multipole hierarchy")
    size = 1 + sum(s.num_equations for s in fluids)
    keep = np.ones(size, dtype=bool)
    for start, stop in tails:
        keep[start:stop] = False

    # Every table species reads at most moments 0, 1 and 2 per hierarchy.
    # Reuse the original accessors and RSA substitutions on packed arrays.
    widths = dict(specs, l_max_g=2, l_max_pol_g=2, l_max_massless_nu=2, l_max_massive_nu=2)
    readers = []
    offset = 1  # Metric eta precedes the fluids.
    for s in fluids:
        reader = type(s)(offset, widths)
        start = s.first_idx
        if offset != int(keep[:start].sum()) or reader.num_equations != int(
            keep[start:start + s.num_equations].sum()
        ):
            raise ValueError(f"Inconsistent compact output layout for {s.name}")
        readers.append(reader)
        offset += reader.num_equations
    if offset != int(keep.sum()):
        raise ValueError("Inconsistent compact output width")
    return tuple(map(int, np.flatnonzero(keep))), tuple(readers)
