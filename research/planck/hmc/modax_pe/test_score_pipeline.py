"""The fused score must not drop any directional derivative or failed mode."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from . import score_pipeline as fused


def problem(dual):
    def prepare(thermal):
        return (thermal[0], thermal[1]), thermal[0]

    def integrate(a, t):
        status = jnp.zeros((len(a), 4, 4), jnp.int32).at[..., 3].set(500)
        status = status.at[:, 1, 0].set((t[:, 0] < 0.0).astype(jnp.int32))
        return a + t, status, None

    def project(h, t, bg, arrays):
        c = ((h + bg) * arrays)[:, None, :]
        jac = jnp.arange(1.0, 7.0)[:, None, None, None] * c[None] if dual else None
        return c, jac

    def score(x, c, jac):
        likelihood = jnp.stack([c[:, 0, 1], c[:, 0, 0], jnp.floor(c[:, 0, 0]), x[:, 0]], axis=1)
        g = x.at[:, :6].add(jnp.sum(jac, axis=(2, 3)).T) if dual else None
        return likelihood, g

    return fused.bind(prepare, integrate, project, score, dual=dual)


@pytest.mark.parametrize("dual", [False, True])
def test_one_call_per_physical_group(dual, tmp_path):
    solve = problem(dual)
    xs = np.random.default_rng(95).normal(size=(6, 8, 27))
    fixed = jnp.asarray(1.2)

    def host(y):
        return y[:, :2], np.ones((len(y), 2))

    reference = []
    for y in xs:
        expected = (2 * y[:, :2] + 1.0) * 1.2
        parts = np.column_stack([expected[:, 1], expected[:, 0], np.floor(expected[:, 0]), y[:, 0]])
        status = np.zeros((8, 4, 4), np.int32)
        status[..., 3] = 500
        entry = dict(parts=parts, c=expected[:, None], stats=status)
        if dual:
            g = y.copy()
            g[:, :6] += np.arange(1.0, 7.0)[None] * expected.sum(-1)[:, None]
            entry["grad"] = g
        reference.append(entry)
    from .integrated_report import summarize

    label = "dual" if dual else "value"
    recorded = np.array([r["parts"][:, :3] for r in reference])
    result = fused.run(
        xs,
        reference,
        host,
        solve,
        fixed,
        jax.devices()[0],
        out=tmp_path,
        label=label,
        recorded=recorded,
    )
    staged = {k: np.concatenate([r[k] for r in reference]) for k in reference[0]}
    staged.update(rows=np.concatenate(xs), recorded=np.concatenate(recorded))
    baseline = dict(batches=6, wall_s=3.0)
    stats = summarize(result, baseline, tmp_path, label, staged, np.ones(27))
    assert stats["batches"] == 6 and stats["lowe_changes"] == 0
    with pytest.raises(ValueError, match="Incomplete integrated calls"):
        summarize(result, dict(baseline, batches=5), tmp_path, label, staged, np.ones(27))
    corrupt = dict(staged, rows=staged["rows"][::-1])
    with pytest.raises(AssertionError):
        summarize(result, baseline, tmp_path, label, corrupt, np.ones(27))
    assert len(result["comparisons"]) == 6
    for x in result["comparisons"]:
        assert x["lowe_changes"] == x["changed_mode_counters"] == 0
        assert x["parts"] < 1.0e-12 and x["c"] < 1.0e-12
        if dual:
            assert x["gradient_relative_l2"] < 1.0e-13
    y = xs[0]
    bad = solve(y, (y[:, :2], -np.ones((8, 2))), fixed)
    with pytest.raises(ArithmeticError):
        fused.check(y, reference[0], bad)


def test_six_requested_batches_from_the_full_observation_bank(tmp_path):
    from .run_pipeline import selected_batches

    x = np.arange(96 * 4 * 27, dtype=float).reshape(96, 4, 27)
    d = x[:, :, :3] + 0.5
    ids = np.arange(96)
    p = tmp_path / "positions.npz"
    np.savez(p, index=ids, x=x, parts=d)
    selected, rows, recorded = selected_batches(p, list(range(27)), 6)
    np.testing.assert_array_equal(selected, ids[:12])
    np.testing.assert_array_equal(rows, x[:12].reshape(6, 8, 27))
    np.testing.assert_array_equal(recorded, d[:12].reshape(6, 8, 3))
    with pytest.raises(ValueError):
        selected_batches(p, list(range(27)), 49)

    def unused(*_args):
        pytest.fail("Malformed comparison metadata reached the expensive physical calculation")

    for invalid in (None, d.reshape(48, 8, 3), recorded[:, :, :2]):
        with pytest.raises(ValueError, match="metadata"):
            fused.run(
                rows,
                rows,
                unused,
                unused,
                None,
                None,
                out=tmp_path,
                label="value",
                recorded=invalid,
            )
