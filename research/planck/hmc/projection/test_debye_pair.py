"""Check native Debye values over segment boundaries and the full physical range."""

import numpy as np
import pytest
from projection import debye_pair as pair
from projection.local import debye, initial_values
from projection.options import Projection


def test_paired_segments():
    spec = np.array(
        [[2, 3, 0, 29.71, 0, 28.096, 0, 32.773], [3770, 1, 3673, 3914, 3679, 3919, 3680, 3921]]
    )
    tab = initial_values(spec, Projection("paired64").radial)
    assert tab.shape == (2, pair.KNOTS, 2) and tab.dtype == np.float64
    for i, row in enumerate(spec):
        high = max(row[3::2])
        # The two sides of every physical interior boundary must independently
        # agree with the native formula, including the transition-adjacent cell.
        edge = np.arange(np.ceil(high / pair.WIDTH), pair.SEGMENTS) * pair.WIDTH
        x = np.concatenate(
            (
                [high],
                edge,
                np.nextafter(edge, 0.0),
                edge + 0.732,
                [np.nextafter(float(pair.LIMIT), 0.0)],
            )
        )
        index = (x / pair.WIDTH).astype(int)
        t = x * (2.0 / pair.WIDTH) - (2 * index + 1)
        for j in range(2):
            poly = tab[i, :, j].reshape(pair.SEGMENTS, -1)
            y = np.polynomial.polynomial.polyval(t, poly[index].T, tensor=False)
            ref = debye(row[0] + j, x)
            assert np.max(abs(y - ref) * x) < 1.0e-11


def test_no_interpolation_across_turning_point():
    with pytest.raises(ValueError):
        pair.coefficients(np.array([[20.0, 0.0, 0.0, 21.0, 0.0, 22.0, 0.0, 22.0]]))


def test_coalesced_degree_loads_visit_the_original_coefficients():
    import jax

    shape = (3, pair.KNOTS, 2)
    tab = np.arange(np.prod(shape), dtype=np.float64).reshape(shape)
    seg = np.arange(pair.SEGMENTS)
    index = (seg // pair.TILE) * (pair.DEGREE + 1) * pair.TILE + seg % pair.TILE
    assert np.unique(index).size == pair.SEGMENTS
    packed = np.asarray(jax.jit(pair.pack)(tab))
    np.testing.assert_array_equal(pair.pack(tab), packed)
    rows = tab.reshape(len(tab), pair.SEGMENTS, pair.DEGREE + 1, 2)
    for n in range(pair.DEGREE + 1):
        np.testing.assert_array_equal(packed[:, index + n * pair.TILE], rows[:, :, n])
    for bad in (tab.astype(np.float32), tab[:, :-1], tab[:, :, 0]):
        with pytest.raises(ValueError):
            pair.pack(bad)
