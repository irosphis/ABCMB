"""Reduce a linear implicit stage when whole rows are identically frozen."""

import jax.numpy as jnp
import numpy as np


def active_rows(pe, code):
    """Static row layout for one combination of ABCMB approximation flags."""
    rows = [0]
    for s in pe.species_list:
        indices = np.arange(s.first_idx, s.first_idx + s.num_equations)
        if code & 4 and s.use_rsa:
            continue
        if getattr(s, "ufa_ktau_trigger", None) and code & 1:
            indices = indices[:3]
        if getattr(s, "three_efa_ktau_trigger", None):
            indices = indices[-3:] if code & 2 else indices[:-3]
        rows.extend(indices)
    return np.asarray(rows, dtype=int)


def reduced_solve(matrix, rhs, active):
    """Solve M x = b for multiple columns when M[off,:] is an identity row.

    This reference implementation assumes one fixed regime per batch. The
    caller must verify the inactive rows and split regimes before batching.
    """
    width = matrix.shape[-1]
    frozen = np.setdiff1d(np.arange(width), active)
    core = matrix[..., active[:, None], active]
    coupling = matrix[..., active[:, None], frozen]
    effective = rhs[..., active, :] - coupling @ rhs[..., frozen, :]
    result = jnp.linalg.solve(core, effective)
    return rhs.at[..., active, :].set(result)
