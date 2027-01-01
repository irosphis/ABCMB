"""Physical projection, matching clock and ordering checks for the short hierarchy."""

import numpy as np
import pytest

from .evolution import Options, solve
from .frozen import HORIZON_ROWS, layout
from .horizon import DROPPED, boundary


def test_projected_rhs_matches_every_retained_basis_column():
    # A linear identity for the boundary closure including the frozen matter inputs.
    full = layout(0, False, True)
    short = layout("horizon", False, True)
    assert len(short.active) == 46 and short.active == HORIZON_ROWS
    assert short.frozen == full.frozen == (100, 101)
    retained = np.array(short.active)
    np.testing.assert_array_equal(short.pattern, full.pattern[np.ix_(retained, retained)])
    rng = np.random.default_rng(217)
    for k in (2e-5, 0.015, 3.0):
        u = rng.normal(size=60)
        for j in (*short.active, *short.frozen):
            y = np.zeros(103)
            y[j] = 1.0
            p = (k, 0.0, -3.0, y[100], y[101])
            reference = np.array(full.rhs(y[:100], -9.5, p, u))[retained]
            actual = np.array(short.rhs(y[retained], -9.5, p, u))
            np.testing.assert_array_equal(actual, reference)
    assert set(DROPPED).isdisjoint(short.active)
    assert set(DROPPED).union(short.active) == set(range(100))


def test_fixed_clock_and_domain():
    k = np.geomspace(7e-6, 4.2, 164)
    join = boundary(k)
    assert np.all(np.diff(join) <= 0.0) and np.all(join <= -7.5)
    assert np.all(np.exp(join) * k <= 2.00001e-6)
    np.testing.assert_array_equal(join.astype(np.float32), join)
    np.testing.assert_array_equal(boundary(k[::-1]), join[::-1])
    with pytest.raises(ValueError, match="positive"):
        boundary([0.0])
    with pytest.raises(ValueError, match="horizon"):
        Options(horizon="short")
    opts = Options(horizon="restart", compact=True, early_system=True, drop_frozen=True)
    with pytest.raises(ValueError, match="horizon"):
        solve(k, 2, opts, controller="guarded")


def test_cold_calls_do_not_enter_balanced_mean():
    from . import horizon_trial as trial

    visits = np.array([trial.order(i) for i in range(6)])
    for arm in trial.ARMS:
        assert np.all((visits == arm).sum(0) == 2)
    log = {
        str(i): dict(
            order=list(trial.order(i)),
            evolution_s={a: [3.0, 1.0] if a != "short" else [1.0, 1.0] for a in trial.ARMS},
            observation_s={a: [0.25, 0.25] for a in trial.ARMS},
        )
        for i in range(6)
    }
    r = trial.summary(log)
    assert r["evolution_s"]["original_over_short"] == 2.0
    assert r["device_s"]["restart_over_short"] == pytest.approx(1.8)
    log["3"]["order"].reverse()
    log["3"]["order"][0] = "unknown"
    with pytest.raises(ValueError, match="visit order"):
        trial.summary(log)


def test_five_phase_work_includes_all_live_copies():
    from .horizon_results import workload

    x = np.zeros((8, 164, 5, 7), dtype=np.int32)
    x[0, 0, 0, [2, 5, 6]] = [100, 24, 24]
    x[0, 0, 1, [2, 5, 6]] = [30, 16, 0]
    check = workload(x)
    assert check["attempts"] == [148, 78, 0, 0, 0] and check["total_attempts"] == 226
