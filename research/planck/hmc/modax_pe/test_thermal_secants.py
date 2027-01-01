"""Check thermal secant normalization, layout and phase-length classifications."""

import numpy as np
import pytest

from . import thermal_columns as columns


def test_small_response_and_moving_table_lengths():
    times = np.array([-1.0, 0.0])
    value = np.array([[[1.0, 2.0], [3.0, 0.0]]])
    predicted = value * 1e-6
    measured = predicted.copy()
    measured[0, 1, 1] += 1e-5
    changed = np.array([[False, True]])
    result = columns._field_errors(value, predicted, measured, changed, times)
    assert result["same_length"]["relative_l2"] == 0
    assert result["changed_length"]["relative_l2"] == pytest.approx(10 / 3)
    assert result["relative_l2"] == pytest.approx(10 / np.sqrt(14))
    assert result["scaled_max"] == pytest.approx(1e-5)
    assert result["peak"]["redshift"] == 0
    assert result["peak"]["length_changed"]
    silent = columns._field_errors(value, 0 * predicted, measured, changed, times)
    assert silent["relative_l2"] is None
    with pytest.raises(ValueError):
        columns._field_errors(value, predicted, measured, changed.T, times)
    with pytest.raises(ArithmeticError):
        columns._field_errors(value, predicted, measured * np.nan, changed, times)


def test_column_order_and_stencil_crossings(monkeypatch):
    x = np.array([[0.022, 0.12, 0.67, 0.054, 3.04, 0.965]] * 2)
    x[1, 0] += 0.001
    coefficients = np.array([2.0, 4.0, -3.0, 1.0])

    def program(rows, diff):
        assert diff
        return (np.asarray(rows), None), None, None

    def history(z):
        rows, _ = z
        level = rows[:, :4] @ coefficients
        return np.vstack((level, np.broadcast_to(coefficients[:, None], (4, 2))))

    def sample(z, dz):
        v = np.broadcast_to(history(z)[..., None], (5, 2, 6145))
        return v, 2 * v

    def encode(z, dz):
        weights = np.arange(1, 65)
        matrix = history(z)[..., None, None] * weights
        return (np.broadcast_to(matrix, (5, 2, columns.Grid().size, 64)),)

    def lengths(rows, name):
        return 10 + (rows[:, 0] > 0.022) if name == "xe" else np.full(2, 11)

    monkeypatch.setattr(columns, "samples", sample)
    monkeypatch.setattr(columns, "counts", lengths)
    record = columns.secants(program, x[None], encode)
    for i, (name, scale) in enumerate(record["step_scales"].items()):
        for row in record["columns"][name]:
            assert row["changed_rows"] == int(i == 0)
            for key in ("xe", "Tm", "OPACITY", "DRAG", "SOUND"):
                factor = {"xe": 1, "Tm": 2}.get(key)
                if factor is None:
                    factor = columns.FIELDS.index(key) + 1
                norm = abs(factor * scale * coefficients[i]) * np.sqrt(2 * 6145)
                assert row[key]["jvp_norm"] == pytest.approx(norm)
                assert row[key]["relative_l2"] < 1e-8
