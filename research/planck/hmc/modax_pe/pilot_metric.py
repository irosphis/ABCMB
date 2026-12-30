"""Fixed whitening for direct trajectories from a separate, frozen posterior fixture."""

import numpy as np

from .measure import digest
from .paired import positions


def pilot(path, encode, names, chains):
    """Exclude the common seed rows before estimating a logit-space covariance."""
    ids, rows, _ = positions(path, len(names), 4)
    x = rows.reshape(-1, len(names))
    if x.shape != (384, 27) or chains not in (2, 4, 8, 16, 32, 64):
        raise ValueError(
            "The fixed posterior pilot requires 384 positions and 2, 4, 8, 16, 32 or 64 chains"
        )
    if len(np.unique(x[:, :6], axis=0)) != len(x):
        raise ValueError("Use distinct positions from the independent paired fixture")
    excluded = max(8, chains)
    samples = encode(x[excluded:])
    if not np.isfinite(samples).all():
        raise ArithmeticError("The pilot must be strictly inside the physical support")
    # Keep all 27 correlations, including the small spectral-amplitude variance.
    cov = np.cov(samples, rowvar=False)
    eigen, vectors = np.linalg.eigh(cov)
    if eigen[0] <= 0 or not np.isfinite(eigen).all():
        raise ArithmeticError("Singular pilot covariance")
    root = (vectors * np.sqrt(eigen)) @ vectors.T
    np.testing.assert_allclose(root @ root.T, cov, rtol=1e-10, atol=1e-11)
    return (
        x[:chains],
        root,
        eigen,
        dict(
            positions_sha256=digest(x),
            first_round=int(ids[0]),
            last_round=int(ids[-1]),
            samples=len(samples),
            excluded=excluded,
            method="symmetric square root of the pilot covariance",
        ),
    )


def limit_curvature(shift, root, c, jac, decode, score, eps=0.002):
    """Shrink steep directions measured by smooth local spectral curvature.

    Only used before the first momentum draw. Curvature uses the pilot
    rows. Every accepted or rejected endpoint gets a new physical solve.
    """
    import jax
    import jax.numpy as jnp

    if eps <= 0 or root.shape != (shift.shape[1],) * 2 or jac.shape != (6, *c.shape):
        raise ValueError("Inconsistent metric geometry")
    reference = decode(shift)[0]

    def smooth(v):
        x, ld, _, _ = decode(shift + v @ root.T)
        delta = x[:, :6] - reference[:, :6]
        model = c + jnp.einsum("id,dijk->ijk", delta, jac)
        parts = score(x, model)
        return jnp.sum(parts[:, 0] + parts[:, 1] + parts[:, 3] + ld)

    gradient = jax.jit(jax.grad(smooth))
    columns = []
    for direction in np.eye(len(root)) * eps:
        v = jnp.broadcast_to(direction, shift.shape)
        columns.append((gradient(-v) - gradient(v)) / (2 * eps))
    h = np.stack(columns, axis=-1)
    if not np.isfinite(h).all():
        raise ArithmeticError("Nonfinite pilot curvature")
    asym = float(np.max(np.abs(h - np.swapaxes(h, -1, -2))))
    h = 0.5 * (h + np.swapaxes(h, -1, -2))
    eigen, basis = np.linalg.eigh(h.mean(0))
    reduction = (basis / np.sqrt(np.maximum(1.0, eigen))) @ basis.T
    final = root @ reduction
    report = dict(
        eps=eps,
        skew=asym,
        curvature=eigen.tolist(),
        max_eigenvalue_before=np.linalg.eigvalsh(h)[:, -1].tolist(),
        max_eigenvalue_after=np.linalg.eigvalsh(reduction @ h @ reduction)[:, -1].tolist(),
    )
    return final, report
