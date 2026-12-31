"""Check CPU rescoring coverage and paired thermal-grid provenance."""

import hashlib
import numpy as np
import pytest

from .residual_record import METHODS, SCORES, crosscheck, grid_change


def test_rescore_requires_every_unique_file_and_component():
    checked = dict(
        count=8,
        components=SCORES,
        files={f"regimes/{key}_000.npz": dict(n=2, max_abs=[1e-10] * 4) for key in METHODS},
        max_abs=[1e-10] * 4,
    )
    assert crosscheck(checked, 1, 2)["count"] == 8
    with pytest.raises(ValueError):
        crosscheck(dict(checked, components=SCORES[::-1]), 1, 2)
    with pytest.raises(ValueError):
        crosscheck(dict(checked, max_abs=[0.0] * 4), 1, 2)
    row = checked["files"].pop("regimes/window_000.npz")
    with pytest.raises(ValueError):
        crosscheck(checked, 1, 2)
    row["max_abs"][0] = np.nan
    checked["files"]["regimes/window_000.npz"] = row
    with pytest.raises(ValueError):
        crosscheck(checked, 1, 2)


def test_check_both_reference_grids_before_measuring_drift(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    logs = []
    for i, path in enumerate((a, b)):
        path.mkdir()
        x = np.array([2.0, 3.0 + i / 16])
        y = np.array([3.0, 4.0])
        np.savez(path / "reference.npz", rows=[0.67], chi=x, measure=y)
        digest = hashlib.sha256(np.stack((x, y)).tobytes()).hexdigest()
        logs.append(
            dict(
                wave_sha256="w",
                stream_sha256="s",
                input_sha256="i",
                fiducial=0.67,
                reference_sha256=digest,
            )
        )
    change = grid_change(a, b, logs)
    assert change["chi"]["max_abs"] == 0.0625
    assert change["measure"]["max_abs"] == 0
    with pytest.raises(ValueError, match="different inputs"):
        grid_change(a, b, [logs[0], dict(logs[1], wave_sha256="other")])
    with pytest.raises(ValueError, match="digest"):
        grid_change(a, b, logs[::-1])
