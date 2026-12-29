"""The two signed contributions must reconstruct the total gradient change."""

import numpy as np
import pytest

from .force_origin import contribution, summarize


def test_cross_term_and_signed_projection():
    rng = np.random.default_rng(13)
    ja, jb = rng.normal(size=(2, 6, 8, 4, 27))
    ua, ub = rng.normal(size=(2, 8, 4, 27))
    a, b = contribution(ja, jb, ua, ub)
    reverse = contribution(jb, ja, ub, ua)
    np.testing.assert_array_equal(a, -reverse[0])
    np.testing.assert_array_equal(b, -reverse[1])
    direct = rng.normal(size=(8, 6))
    scales = np.geomspace(1.0e-4, 1.0e-2, 6)
    out = summarize(a, b, direct, scales)
    expected = np.einsum("dbcl,bcl->bd", jb, ub) - np.einsum("dbcl,bcl->bd", ja, ua) + direct
    np.testing.assert_allclose(out["total"]["shifts"], expected, atol=1.0e-12)
    assert abs(sum(v["projection"] for k, v in out.items() if k != "total") - 1) < 1.0e-12


def test_no_artificial_fraction_on_equal_inputs():
    a = np.ones((6, 8, 4, 27))
    u = a[0]
    with pytest.raises(ValueError):
        summarize(*contribution(a, a, u, u), np.zeros((8, 6)), np.ones(6))
