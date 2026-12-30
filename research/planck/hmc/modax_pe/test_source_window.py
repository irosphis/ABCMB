"""Audit dynamically sample-limited steps and the resulting lower bound."""

import numpy as np
import pytest

from . import step_limit, work_counts


def trial(dt, t, first, h):
    text = step_limit.ceiling(h, source_window=True)
    state = dict(dt=dt, t=t, times=(t, first))
    exec(text.strip(), {}, state)
    return state["dt_use"]


def test_first_save_never_straddled_by_long_step():
    h = 0.03
    for proposed in (0.0001, 0.02, 0.03, 0.04, 0.2, 3.0):
        for first in (-8.0, -7.4, -7.2, -7.0, -6.25):
            for t in np.linspace(-8.0, -6.0, 119):
                size = trial(proposed, t, first, h)
                assert 0.0 < size <= proposed
                if t >= first:
                    assert size == min(proposed, h)
                if size > h:
                    assert t + size <= first + 1.0e-15
                if first - t >= proposed:
                    assert size == proposed


def test_floor_with_empty_intervals():
    # The first and third phases contain only an exit. No interpolation
    # time within them requires the dense-output cap.
    edges = np.array([-4.0, -3.0, -3.0, -2.0, 0.0])[:, None, None]
    w = np.zeros((1, 1, 4, 3), dtype=int)
    w[0, 0, :, 0] = w[0, 0, :, 2] = [1, 0, 1, 5]
    result = work_counts.floor(edges, w, 0.25, first_save=[-1.0])
    assert result["mandatory"] == [1, 0, 1, 5]
    with pytest.raises(ValueError):
        work_counts.floor(edges, w, 0.25, first_save=[-1.5])
    with pytest.raises(ValueError):
        work_counts.floor(edges, w, 0.25, first_save=[-1.0, -1.0])
    # Entrances and exits are still mandatory boundaries.
    assert work_counts.floor(edges, w, 0.25, first_save=[1.0])["mandatory"] == [1, 0, 1, 1]


@pytest.mark.parametrize("corrupt", [None, "end", "saves", "counts", "failed"])
def test_anchor_group(corrupt):
    import jax.numpy as jnp
    from .groups import grouped

    def solve(tab, state, ts, p, w, **opts):
        np.testing.assert_array_equal(ts[::4, 0, :], jnp.array([[0.0, 0.0, 1.0, 2.0]] * 2))
        np.testing.assert_array_equal(ts[1::4, 0, :], jnp.array([[0.0, 1.0, 1.0, 2.0]] * 2))
        value = state.at[0].set(jnp.where((ts[:, :, 1] == 0.0)[..., None], 7.0, -8.0))
        hist = value[:, :, :, None, :] + ts[None, :, :, :, None]
        counts = jnp.zeros((8, 3, 3), dtype=jnp.int32)
        counts = counts.at[:, :, 0].set(jnp.where(ts[:, :, 1] == 0.0, 10, 6))
        counts = counts.at[:, :, 2].set(counts[:, :, 0])
        if corrupt == "end":
            value = value.at[0, 3, 0, 0].add(1.0)
        if corrupt == "saves":
            hist = hist.at[0, 3, 0, 2, 0].add(1.0)
        if corrupt == "failed":
            hist = hist.at[0, 0, 0, 2, 0].set(jnp.nan)
        if corrupt == "counts":
            counts = counts.at[3, 0, 0].add(1)
        return value, hist, counts

    t = jnp.broadcast_to(jnp.arange(3.0), (2, 3, 3))
    x = jnp.arange(5 * 2 * 3 * 2, dtype=float).reshape(5, 2, 3, 2)
    y, h, w = grouped(
        solve,
        jnp.zeros((2, 4, 5, 2)),
        x,
        t,
        t,
        np.zeros((6, 2)),
        constants=None,
        limit=1,
        window_control=True,
    )
    if corrupt:
        assert np.isnan(y[:, 0, 0]).all() and np.isfinite(y[:, 1]).all()
    else:
        np.testing.assert_array_equal(y[0], 7.0)
        np.testing.assert_array_equal(y[1:], x[1:])
        np.testing.assert_array_equal(h, y[:, :, :, None, :] + t[None, :, :, :, None])
        np.testing.assert_array_equal(w[0, 0], [10, 0, 10, 6, 0, 6])
        record = work_counts.anchored_totals(np.stack([w] * 4, axis=2))
        assert record["trajectory_attempts"] == 24 * (10 + 3 * 6)


def test_probe_build(tmp_path, monkeypatch):
    from .reader import _specialization

    p = (1, True, False, "fp32", True, "early", True)
    base, _ = _specialization(*p)
    extra, _ = _specialization(*p, window_control=True)
    assert not getattr(base.hook, "_abcmb_window", False)
    assert extra.hook._abcmb_window
    assert base.rhs is extra.rhs
    assert base.hook is not extra.hook
    with pytest.raises(ValueError, match="complete matrix"):
        step_limit.build(tmp_path / "bad", 0.03, probe_window=True)
    dest = tmp_path / "probe"
    step_limit.build(
        dest,
        0.03,
        affine=True,
        coupled=True,
        stage_fields=True,
        selected_saves=True,
        probe_window=True,
    )
    file = dest / "modax" / "_generated.py"
    monkeypatch.setattr(step_limit, "source", lambda: file)
    assert step_limit.describe()["ceiling_scope"] == "probe"
    code = file.read_text()
    compile(code, "probe", "exec")
    for flag, expected in [(True, 0.5), (False, 0.03)]:
        from textwrap import dedent

        state = dict(dt=0.8, t=-1.0, times=(-1.0, -0.5), PREFIX=flag)
        exec(dedent(step_limit.ceiling(0.03, "probe")), {}, state)
        assert state["dt_use"] == expected


def test_prefix_build(tmp_path, monkeypatch):
    dest = tmp_path / "prefix"
    step_limit.build(
        dest,
        0.03,
        affine=True,
        coupled=True,
        stage_fields=True,
        selected_saves=True,
        source_window=True,
    )
    file = dest / "modax" / "_generated.py"
    monkeypatch.setattr(step_limit, "source", lambda: file)
    record = step_limit.describe()
    assert record["max_step"] == 0.03
    assert record["ceiling_scope"] == "source_window"
    file.write_text(file.read_text().replace("times[1] - t", "times[2] - t"))
    with pytest.raises(ValueError, match="Unrecognized"):
        step_limit.describe()


def test_adaptive_response_respects_table_assignment(tmp_path, monkeypatch):
    from textwrap import dedent

    for flag in ("source_window", "probe_window"):
        with pytest.raises(ValueError):
            step_limit.build(
                tmp_path / "mixed",
                0.03,
                selected_saves=True,
                adaptive_followers=True,
                **{flag: True},
            )
    with pytest.raises(ValueError):
        step_limit.build(tmp_path / "unsafe", 0.03, adaptive_followers=True)
    dest = tmp_path / "response"
    step_limit.build(
        dest, 0.03, selected_saves=True, adaptive_followers=True, directed=True, stage_storage=True
    )
    file = dest / "modax" / "_generated.py"
    monkeypatch.setattr(step_limit, "source", lambda: file)
    assert step_limit.describe()["ceiling_scope"] == "followers"
    compile(file.read_text(), "followers", "exec")
    # The row id remains invariant under the two GPU launch permutations.
    from .passive import order

    for separate in (False, True):
        rows = np.tile(np.arange(8), 37)[order(8 * 37, separate)][:, None]
        for tagged in (False, True):
            policy = compile(dedent(step_limit.ceiling(0.03, "followers")), "controller", "exec")
            for i, (row,) in enumerate(rows):
                for dt in (0.001, 0.25):
                    state = dict(dt=dt, PREFIX=tagged, i=i, rows=rows)
                    exec(policy, {}, state)
                    expected = dt if tagged and row % 4 else min(dt, 0.03)
                    assert expected == state["dt_use"]
    file.write_text(file.read_text().replace("rows[i, 0] % 4", "rows[i, 0] % 3"))
    with pytest.raises(ValueError, match="Unrecognized"):
        step_limit.describe()


def test_hierarchy_keeps_full_anchor_and_late_dense_grid(tmp_path, monkeypatch):
    from textwrap import dedent

    from .reader import _specialization

    path = tmp_path / "hierarchy"
    step_limit.build(
        path,
        0.03,
        selected_saves=True,
        adaptive_followers="hierarchy",
        stage_storage=True,
        directed=True,
    )
    file = path / "modax" / "_generated.py"
    monkeypatch.setattr(step_limit, "source", lambda: file)
    assert step_limit.describe()["ceiling_scope"] == "hierarchy"
    compile(file.read_text(), "history", "exec")
    code = compile(dedent(step_limit.ceiling(0.03, "hierarchy")), "ceiling", "exec")
    for phase in ("early", 2, 3):
        system, _ = _specialization(1, True, False, "fp32", True, phase, True, window_control=True)
        assert system.hook._abcmb_early == (phase == "early")
        rows = np.array([[7], [0], [5], [4], [1], [6]])
        for i, (row,) in enumerate(rows):
            for tagged in (True, False):
                for t in (-2.0, -0.4, 0.0, 0.6):
                    first = 0.0 if row % 4 else -2.0
                    scope = dict(
                        dt=0.8,
                        t=t,
                        times=(-2.0, first),
                        PREFIX=tagged,
                        EARLY=system.hook._abcmb_early,
                        i=i,
                        rows=rows,
                    )
                    exec(code, {}, scope)
                    expected = 0.03
                    if tagged and row % 4:
                        expected = 0.8 if phase == "early" else trial(0.8, t, first, 0.03)
                    assert scope["dt_use"] == expected
    file.write_text(file.read_text().replace("PREFIX and EARLY", "PREFIX or EARLY"))
    with pytest.raises(ValueError, match="Unrecognized"):
        step_limit.describe()


def test_early_floor_respects_zero_duration_and_late_follower_saves():
    edges = np.array([-5.0, -4.0, -4.0, -3.0, -1.0])[:, None, None]
    work = np.zeros((1, 1, 4, 3), dtype=int)
    work[..., 0] = work[..., 2] = [1, 0, 3, 8]
    result = work_counts.floor(edges, work, 0.25, first_save=[-3.5], uncapped=2)
    assert result["mandatory"] == [1, 0, 3, 8]
    assert result["ceiling"] == [None, None, 0.25, 0.25]
    assert work_counts.floor(edges, work, 0.25, uncapped=4)["mandatory"] == [1, 0, 1, 1]
    with pytest.raises(ValueError):
        work_counts.floor(edges, work, 0.25, first_save=[-5.0], uncapped=2)
    with pytest.raises(ValueError):
        work_counts.floor(edges, work, 0.25, first_save=[-3.5], uncapped=3)
