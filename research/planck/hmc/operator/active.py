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


def solve_from_rhs(field, scale, rhs, active):
    """Build and solve only the active rows using the original linear field.

    The fixed mask must describe the actual stage, not the initial point
    of the trajectory. A nonzero frozen slope contributes through F(b_f).
    """
    import jax

    # For a linear field, F(e_j) is the j-th column of its Jacobian.
    basis = jnp.eye(len(active), dtype=rhs.dtype)
    probes = jnp.zeros((len(active), rhs.size), dtype=rhs.dtype).at[:, active].set(basis)
    frozen_rhs = rhs.at[active].set(0.)
    values = jax.vmap(field)(jnp.concatenate((probes, frozen_rhs[None, :])))[..., active]
    matrix = basis - scale * values[:-1].T
    solution = jnp.linalg.solve(matrix, rhs[active] + scale * values[-1])
    return rhs.at[active].set(solution)
