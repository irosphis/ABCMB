"""Check matched optical accounting independently of GPU timing."""

import json
import numpy as np
from . import tail_work as tail


def test_reuse_and_replay(tmp_path):
    x = np.random.default_rng(171).normal(size=(6, 8, 27))
    points = []

    def inputs(y):
        points.append(y)
        return np.ones(5), np.ones(5), (1, 2, 3), (), y

    def projection(h, t, bg, index):
        full = len(h) == 5
        assert (bg[1] is not None) == full and len(t) == len(h)
        c = np.zeros((8, 4, 2509))
        c[:, :, 2] = 1 + index * 1.0e-10
        return c, np.ones((6, 8, 4, 2509)) if full else None

    def score(y, c, jac):
        return c[:, :, 2], y if jac is not None else None

    def physical(y, c, jac):
        return np.zeros_like(y)

    maps = dict(zip(tail.LABELS, [0, 1, 2], strict=True))
    calls = {(v, k): projection for v in [False, True] for k in maps}
    log = dict(scales=np.ones(27).tolist(), names=[f"p{j}" for j in range(27)])

    # The prior is independent of the sky and must remain unchanged.
    def fixed_target(y, c, jac):
        parts, g = score(y, c, jac)
        parts[:, 3] = 0
        return parts, g

    tail.compare(
        tmp_path, log, x, np.ones((6, 8, 3)), inputs, (maps, calls, {}), fixed_target, physical
    )
    assert len(points) == 6 and len(list(tmp_path.glob("*.npz"))) == 36
    summary = tail.summarize(tmp_path, log)
    json.dumps(summary, allow_nan=False)
    assert summary["dual"]["paired"]["max_relative_jacobian"] == 0.0
    assert summary["value"]["paired"]["vs_native"]["delta"]["max_abs"] < 1.0e-9
