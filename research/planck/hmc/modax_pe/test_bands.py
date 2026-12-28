"""Check band accounting with a quadratic, correlated spectral likelihood."""

import numpy as np
import pytest

from .bands import high_ell


def test_spectral_bands():
    rng = np.random.default_rng(11238)
    scale = np.arange(1.0, 7.0)
    rows = rng.normal(size=(2, 27))
    weights = rng.normal(size=(4, 2509))
    weights[2] = 0.0
    weights[:, :30] = 0.0

    def point():
        c = rng.normal(size=(2, 4, 2509))
        jac = rng.normal(size=(6, *c.shape))
        t = (c * weights).sum((1, 2))
        gc = weights * t[:, None, None]
        parts = np.zeros((2, 4))
        parts[:, 0] = 0.5 * t**2
        return {"c": c, "rows": rows, "jac": jac, "gc": gc, "parts": parts}

    left, right = point(), point()
    result = high_ell(left, right, scale)
    assert result["max_closure"] < 1.0e-9
    assert len(result["bands"]) == 18
    change = sum(
        np.array(s["scaled_force_from_jac"]) + s["scaled_force_from_sky"]
        for s in result["bands"].values()
    )

    def grad(z):
        return np.einsum("dbcl,bcl->bd", z["jac"], z["gc"]) * scale

    np.testing.assert_allclose(change, grad(right) - grad(left), rtol=1.0e-11)
    del right["jac"]
    assert "scaled_force_from_sky" not in high_ell(left, right, scale)["bands"]["TT_1000_1499"]
    right["parts"][0, 0] += 10.0
    with pytest.raises(AssertionError):
        high_ell(left, right, scale)
