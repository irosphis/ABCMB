"""Check the paired response launch geometry independently of the GPU."""

import numpy as np
import pytest

from .response_width import counts, join


@pytest.mark.parametrize("width", [8, 16])
def test_wave_packing(width):
    work = np.zeros((16, 164, 4, 7), dtype=np.int32)
    work[..., 2] = 6
    work[..., 5] = 5
    work[..., 6] = 5  # every optical-depth equation has zero initial data
    results = counts(work, width)
    assert results["attempts"] == [16 * 164 * (6 + 5 + 5)] * 4
    assert results["warp_slots"] == results["attempts"]
    # Only one tau lane takes a step in this phase. The enclosing warp
    # pays for all 32 lanes. The other three cohorts occupy whole warps.
    work[3, 44, 1, 6] = 0
    after = counts(work, width)
    assert after["attempts"][1] == results["attempts"][1] + 5
    assert after["warp_slots"][1] == results["warp_slots"][1] + 32 * 5
    work[0, 0, 0, 6] = 2
    with pytest.raises(ValueError):
        counts(work, width)


def test_order_is_by_cosmology_within_columns():
    a = np.arange(5 * 8 * 3).reshape(5, 8, 3)
    before, after = (a,) * 5, (a + 13,) * 5
    result = join((before, after))
    for item in result:
        np.testing.assert_array_equal(item[:, :8], a)
        np.testing.assert_array_equal(item[:, 8:], a + 13)
    with pytest.raises(ValueError):
        join((before, after[:-1]))
