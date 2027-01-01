"""Check the selected-state output guard in the pinned modax stepper."""

import ast
import json

import numpy as np
import pytest

from . import band_force, prebuild, reuse_padding, step_limit
from .evolution import solve


def test_repeated_output_specialization(tmp_path, monkeypatch):
    dest = tmp_path / "modax-overlay"
    reuse_padding.overlay(dest)
    path = dest / "modax" / "_generated.py"
    monkeypatch.setattr(step_limit, "source", lambda: path)
    tag = step_limit.describe()
    assert tag["padded_outputs"] == "probe"
    assert prebuild.configuration("reuse-padding", tag) == prebuild.configuration("together", tag)
    opts = band_force.options(tag, passive_tau=True)
    with pytest.raises(ValueError, match="anchored"):
        solve([0.002, 0.03], 8, opts, reuse_padding=True)
    original = reuse_padding.transform(path.read_text(), undo=True)
    with pytest.raises(ValueError, match="marker"):
        reuse_padding.transform(original, undo=True)
    with pytest.raises(ValueError):
        reuse_padding.transform(original.replace("picked_value(", "different("))


def test_clipped_interpolant_is_reused_only_for_exact_repeats(tmp_path):
    dest = tmp_path / "probe"
    reuse_padding.overlay(dest)
    tree = ast.parse((dest / "modax" / "_generated.py").read_text())
    conditions = [
        n.test
        for n in ast.walk(tree)
        if isinstance(n, ast.If) and "REUSE_PADDING" in ast.unparse(n.test)
    ]
    assert len(conditions) == 1
    condition = compile(ast.Expression(conditions[0]), "<Rodas5P guard>", "eval")
    # The first dense evaluation after an initial slot must run even when
    # that slot is the left endpoint of a constant stretch.
    for dtype in (np.float32, np.float64):
        left = dtype(-4)
        near = np.nextafter(left, dtype(-3))
        times = np.array([left, left, left, left, near, -1, -1, 0, 0], dtype=dtype)
        for reuse, expected in ((False, list(range(1, 9))), (True, [1, 4, 5, 7])):
            slots, result = [], []
            for i in range(1, len(times)):
                if eval(
                    condition,
                    {"__builtins__": {}},
                    dict(times=times, save_idx=i, REUSE_PADDING=reuse),
                ):
                    slots.append(i)
                    value = times[i]
                result.append(value)
            assert slots == expected
            np.testing.assert_array_equal(result, times[1:])


def test_clipped_knot_counts_and_skipped_rows():
    from .padding_trial import slots

    # The left marker at x=-5 is followed by one interior sample, then
    # both the clipped x=0 and the terminal slot at x=-2.
    edges = np.array([[[-5.0, -2.0, -1.0, -1.0, 0.0]]])
    saves = np.array([[-3.0, 0.0]])
    work = np.zeros((1, 1, 4, 7), dtype=np.int32)
    work[..., 0, [2, 5, 6]] = [8, 6, 6]
    counted = slots(edges, saves, work)
    assert counted["requests"] == [12, 0, 0, 0]
    # The 2 executing followers repeat their marker. All 3 repeat the terminal.
    assert counted["repeated"] == [5, 0, 0, 0]
    with pytest.raises(ValueError):
        slots(edges, saves[:, ::-1], work)


def test_reuse_timing_includes_all_warm_groups():
    from .padding_trial import summarize

    pair = ["standard", "reuse"]
    log = []
    for i in range(6):
        costs = [77.0, 88.0] if i < 2 else [1.0, 3.0]
        order = pair[::-1] if i % 2 else pair
        log.append(
            dict(
                order=order + order[::-1],
                seconds={"standard": costs, "reuse": [1.0, 1.0]},
                requests=[100, 200, 0, 0],
                repeated=[80, 20, 0, 0],
                changes=[0] * 5,
            )
        )
    result = summarize(log)
    assert result["exact"] and result["ratio"] == 2
    assert result["fraction"] == pytest.approx(1 / 3)
    log[0]["changes"][1] = 4
    assert not summarize(log)["exact"]
    log[1]["order"] = log[2]["order"]
    with pytest.raises(ValueError, match="balanced"):
        summarize(log)


def test_reuse_guard_requires_distinct_cuda_images(tmp_path):
    from .padding_trial import verify_images

    def write(path, variant, collision=False):
        jobs = [
            dict(
                phase=p,
                states=44,
                params=18,
                copies=4,
                threads=32,
                sha256=("together" if collision and p == 2 else variant) + str(p),
            )
            for p in (0, 2, 3)
        ]
        entry = dict(
            variant=variant,
            target=[7, 5],
            precision="single",
            kernel={"padded_outputs": "probe"},
            images=jobs,
        )
        (tmp_path / path).write_text(json.dumps(entry))

    write("compile_together.json", "together")
    write("compile_padding.json", "reuse-padding")
    assert len(verify_images(tmp_path)["reuse-padding"]) == 3
    write("compile_padding.json", "reuse-padding", True)
    with pytest.raises(ValueError, match="Identical binaries"):
        verify_images(tmp_path)
