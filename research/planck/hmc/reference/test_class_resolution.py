"""The controller, worker configuration and posterior analysis must use one CLASS grid."""

import pytest

from forward.class_anchor import RESOLUTIONS
from reference.class_endpoint import ClassEndpoint
from reference.samples import class_resolution


def test_original_checkpoint():
    endpoint = ClassEndpoint("python", None, 4)
    assert endpoint.accuracy() == {}
    assert class_resolution({"reference_workers": 4}) == {}
    with pytest.raises(ValueError, match="CLASS accuracy"):
        ClassEndpoint("python", None, 4, "unknown")


@pytest.mark.parametrize("level", ["refined", "tight"])
def test_reference_grid(level):
    endpoint = ClassEndpoint("python", None, 4, level)
    cfg = endpoint.accuracy()
    assert cfg["reference_overrides"] == RESOLUTIONS[level]
    with pytest.raises(ValueError):
        class_resolution(cfg)
    record = dict(reference_workers=4, **cfg)
    assert class_resolution(record) == cfg
    changed = endpoint.accuracy()
    changed["reference_overrides"]["k_step_sub"] *= 2
    with pytest.raises(ValueError):
        class_resolution(dict(reference_workers=4, **changed))
    assert class_resolution(record) == cfg
