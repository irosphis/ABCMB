"""The staged compiler and the resource reader must describe identical launches."""

from dataclasses import replace

import pytest

from .prebuild import variants
from .reader import launch_plan


@pytest.mark.parametrize(
    "label", ["value", "native", "directed", "window", "combined", "slots", "together"]
)
def test_precompiled_phase_abi(label, monkeypatch):
    monkeypatch.setenv("ABCMB_MODAX_CACHE", "1")
    # The cache setting belongs to the process, so clear the local plan cache
    # before and after emulating a new process.
    from .reader import _specialization

    _specialization.cache_clear()
    try:
        config, count = variants()[label]
        assert (count == 0) == (label == "value")
        assert config == replace(
            variants()["native"][0],
            directed_control=label in ("directed", "combined", "together"),
            window_control=label in ("window", "combined", "together"),
            storage_control=label in ("slots", "together"),
        )
        result = [launch_plan(config, count, phase) for phase in range(4)]
        assert result[0][0] is result[1][0]
        for phase, (system, options, copies, width, params) in enumerate(result):
            assert system.n == (100, 100, 34, 7)[phase]
            assert copies == (4 if count else 1)
            assert width == int(bool(count))
            assert params == (11 if phase < 2 else 18) * (1 + width)
            assert options.cache and not options.save_history
            assert bool(getattr(system.hook, "_abcmb_window", False)) == config.window_control
            assert bool(getattr(system.hook, "_abcmb_directed", False)) == config.directed_control
            assert bool(getattr(system.hook, "_abcmb_storage", False)) == (
                config.storage_control and phase < 2
            )
    finally:
        _specialization.cache_clear()


def test_unstaged_abi():
    # The production resource reader still supports an unrestricted hierarchy.
    from .evolution import Options

    system, _, copies, width, params = launch_plan(Options(), 4, None)
    assert system.n == 103 and copies == 1 and width == 4 and params == 15
