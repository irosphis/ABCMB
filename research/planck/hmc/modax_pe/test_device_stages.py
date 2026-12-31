"""Keep the inadmissible solver timing out of the optical and thermal speed comparisons."""

import json
from pathlib import Path

import numpy as np
import pytest

from .device_stages import paired, physical, summarize

HERE = Path(__file__).resolve().parent


def test_recorded_stages():
    name, rows = summarize(HERE)
    assert name == "Tesla T4"
    assert len(rows) == 5
    assert rows[-1]["group"] == "High-wave optical integral"
    assert rows[-1]["faster"] == 12
    assert rows[-1]["paired_median"] == pytest.approx(2.34695815)
    assert all("solver" not in row["after"] for row in rows)


@pytest.mark.parametrize("fault", ("invalid", "alias", "basis", "unexpected", "reorder"))
def test_invalid_or_coupled_optics_are_rejected(fault):
    s = json.loads((HERE / "physical-save-t4.json").read_text())
    w = json.loads((HERE.parent / "projection/time-panels-t4.json").read_text())
    if fault == "invalid":
        s["warm"][4]["work_delta"]["observer_zero"] = False
    elif fault == "alias":
        w["source_path"] = "direct"
    elif fault == "basis":
        w["time_projection"]["basis_sha256"] = "wrong"
    elif fault == "unexpected":
        s["qualified"] = True
    elif fault == "reorder":
        w["warm"].reverse()
    with pytest.raises(ValueError):
        physical(s, w)


@pytest.mark.parametrize("bad", (np.inf, 0, -1, np.nan))
def test_malformed_records(bad):
    x = np.ones((12, 2))
    x[0, 0] = bad
    with pytest.raises(ValueError):
        paired("Group", "A", "B", x)
