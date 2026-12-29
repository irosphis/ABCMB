"""Check normalization and independence of the schedule comparison."""

import numpy as np
import pytest

from .compare_schedules import work


def test_whole_chain_motion():
    x = (
        np.arange(13)[:, None, None]
        * np.array([0.0, 1.0, 2.0])[None, :, None]
        * np.arange(1, 7)[None, None, :]
    )
    stats, boot = work(x, np.arange(1, 7), 2.0, np.random.default_rng(3))
    np.testing.assert_allclose(stats["by_parameter"], 5.0 / 3.0)
    assert stats["per_second"] == 2.5
    # Resample complete time series. Drawing independent jumps could give
    # fractional sums even though each whole-chain contribution is integral.
    np.testing.assert_array_equal(boot * 2, np.rint(boot * 2))
    assert 0.0 in boot and 6.0 in boot
    with pytest.raises(ValueError):
        work(x, np.zeros(6), 2.0, np.random.default_rng())
    with pytest.raises(ValueError):
        work(x, np.ones(6), np.nan, np.random.default_rng())


def test_declare_pilot_variation():
    from .compare_schedules import metric_change

    def pilot(scale):
        root = np.diag([1.0, scale])
        shift = np.array([[0.1, 0.2], [0.3, 0.4]])
        return dict(
            root=root,
            origin=-shift @ np.linalg.inv(root).T,
            shift=shift,
            pilot_mean=np.zeros(2),
            pilot_root=np.eye(2),
            x=shift,
            scale=np.ones(2),
        )

    a, b = pilot(2.0), pilot(2.000001)
    with pytest.raises(ValueError):
        metric_change(a, b, 0.0)
    report = metric_change(a, b, 1e-5)
    np.testing.assert_allclose(report["relative_operator"], 5e-7)
    with pytest.raises(AssertionError):
        metric_change(a, b | {"x": b["x"] + 1e-12}, 1e-5)
    with pytest.raises(ValueError):
        metric_change(a, pilot(2.3), 1e-5)
