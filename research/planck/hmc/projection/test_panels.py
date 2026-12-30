"""Packed residual words, segment geometry, and host/device type agreement."""

import numpy as np
import pytest

from . import panels
from .debye_pair import Layout
from .radial import radial_source


@pytest.mark.parametrize("tag", tuple(panels.PANELS))
def test_table(tag):
    panel = panels.PANELS[tag]
    rows = np.random.default_rng(12).normal(size=(2, panel.grid.knots, 2))
    words = panel.encode(rows)
    assert words.shape == (2, panel.knots, 2)
    assert words.ctypes.data % 16 == 0 and words.flags.c_contiguous
    x = rows.reshape(2, -1, panel.grid.degree + 1, 2)
    y = words.reshape(2, -1, panel.pairs, 2)
    head = panel.leading
    assert np.array_equal(y[:, :, :head].view(np.float64), x[:, :, :head])
    tail = np.ascontiguousarray(y[:, :, head:])
    if panel.compact:
        assert words.dtype == np.uint64
        np.testing.assert_array_equal(
            tail.view(np.float32).reshape(x[:, :, head:].shape),
            x[:, :, head:].astype(np.float32),
        )
    else:
        np.testing.assert_array_equal(words, rows)
    for count in (1, 2, 5):
        kernel, binding = radial_source(count, tag)
        assert f"#define LOCAL_KNOTS {panel.knots}" in kernel
        assert f"#define PANEL_PAIRS {panel.pairs}" in kernel
        assert ("DataType::U64" in binding) == panel.compact
        assert ("#define PANEL_COMPACT" in kernel) == panel.compact
    for invalid in (rows.astype(np.float32), rows[:, :-1], rows[..., 0]):
        with pytest.raises(ValueError):
            panel.encode(invalid)
    rows[0, 0, 1] = np.nan
    with pytest.raises(ValueError):
        panel.encode(rows)


def test_invalid_blocks():
    for grid, lead in (
        (panels.UNIT, 8),
        (Layout(2, 12, 1, True), 6),
        (Layout(2, 13, 2, True), 4),
        (Layout(2, 5, 1, True), 6),
        (Layout(2, 13, 1, False), 6),
    ):
        with pytest.raises(ValueError):
            panels.Panel(grid, lead, True)


@pytest.mark.parametrize("mode", ("residual4", "residual6"))
def test_residual_envelope(mode):
    from .panel_audit import residual_envelope

    panel = panels.PANELS[mode]
    grid = panel.grid
    raw = np.random.default_rng(624).normal(size=(1, grid.knots, 2))
    coeff = raw.reshape(-1, grid.degree + 1, 2)
    coeff *= 0.2 ** np.arange(grid.degree + 1)[None, :, None]
    bounds = residual_envelope(raw, panel)
    assert bounds["segments"] == 2 * grid.segments
    for phase in (-1.0, -0.723, 0.1234, 0.9999):
        exact = np.zeros((grid.segments, 2))
        low = exact.astype(np.float32)
        for n in range(grid.degree, panel.leading - 1, -1):
            exact = exact * phase + coeff[:, n]
            low = low * np.float32(phase) + coeff[:, n].astype(np.float32)
        delta = abs(exact - low)
        assert 0 < delta.max() <= bounds["max_abs"]
        assert (delta * (np.arange(grid.segments) + 1)[:, None]).max() <= bounds["max_x_scaled"]
    coeff[0, -1, 0] = 2
    with pytest.raises(ValueError):
        residual_envelope(raw, panel)
    with pytest.raises(ValueError):
        residual_envelope(raw, panels.PANELS["blocks64"])
