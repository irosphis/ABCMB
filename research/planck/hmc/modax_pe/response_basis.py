"""Compress a fixed set of physical Jacobians for position-dependent momentum kicks."""

import numpy as np


def expand(rows, jac):
    """Least squares in six centered physical coordinates, once before the chain.

    Returns derivatives only. The basis neither predicts a sky nor evaluates a score.
    Each Jacobian slice is dC/dx for the actual row, in physical parameter units.
    """
    rows, jac = np.asarray(rows), np.asarray(jac)
    if (
        rows.ndim != 2
        or rows.shape[1] < 6
        or len(rows) < 7
        or jac.ndim != 4
        or jac.shape[:2] != (6, len(rows))
        or any(a.dtype != np.float64 or not np.isfinite(a).all() for a in (rows, jac))
    ):
        raise ValueError("Expected finite double pilot rows with six spectral responses")
    x = rows[:, :6]
    center = x.mean(0)
    spread = x.std(0)
    if np.any(spread <= 0):
        raise ValueError("Constant physical coordinate in the response pilot")
    design = (x - center) / spread
    left, singular, right = np.linalg.svd(design, full_matrices=False)
    if singular[-1] <= np.sqrt(np.finfo(float).eps) * singular[0]:
        raise ValueError("Ill-conditioned physical response pilot")
    weights = ((right.T / singular) @ left.T) / spread[:, None]
    average = jac.mean(1)
    delta = (jac - average[:, None]).swapaxes(0, 1)
    slopes = (weights @ delta.reshape(len(x), -1)).reshape(6, *average.shape)
    terms = np.concatenate((average[None], slopes), axis=0)
    if not np.isfinite(terms).all():
        raise ArithmeticError("Nonfinite response basis")
    return terms, dict(
        center=center.tolist(),
        spread=spread.tolist(),
        condition=float(singular[0] / singular[-1]),
        basis_terms=len(terms),
        points=len(x),
    )


def verify(rows, jac, terms, info):
    """Allow differences in small SVD reductions across CPU libraries."""
    computed, meta = expand(rows, jac)
    if terms.shape != computed.shape or info["points"] != len(rows) or info["basis_terms"] != 7:
        raise ValueError("Malformed response basis")
    for k in ("center", "spread", "condition"):
        np.testing.assert_allclose(meta[k], info[k], rtol=1.0e-12, atol=1.0e-15)
    # Compare each order, physical column and spectrum separately. The
    # TT derivatives cannot set the error scale of the BB derivatives.
    scale = np.max(np.abs(computed), axis=-1)
    error = np.max(np.abs(terms - computed), axis=-1)
    if not np.all(error <= 5.0e-11 * scale + 1.0e-13):
        raise ArithmeticError("Pilot response basis disagrees with the physical columns")
