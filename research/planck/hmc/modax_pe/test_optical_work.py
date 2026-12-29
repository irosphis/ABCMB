"""Check synchronized optical comparisons on two exact scalar score evaluations."""

import json

import jax.numpy as jnp
import numpy as np

from .optical_work import compare, summarize


def test_matched_rows_and_time_order(tmp_path):
    calls = []
    rows = np.random.default_rng(164).normal(size=(6, 8, 27))
    control = [dict(parts=jnp.zeros((8, 4))) for _ in rows]

    def arm(label):
        def run(y):
            calls.append(label)
            return jnp.zeros((8, 4, 2509)), jnp.zeros((8, 4)), jnp.asarray(y)

        return run

    arms = {k: arm(k) for k in ("columns", "adjoint")}
    log = {}
    compare(tmp_path, log, rows, np.zeros((6, 8, 3)), lambda y: (y,), control, arms)
    assert calls == ["columns", "adjoint"] + ["columns", "adjoint", "adjoint", "columns"] * 3
    result = summarize(tmp_path, log["optical_work"], np.ones(27))
    json.dumps(result, allow_nan=False)
    assert result["raw_simall_changes"] == 0
    assert result["max_baseline_change"] == 0
    assert result["smooth"]["relative_cosmology"]["max"] == 0
    assert len(result["seconds"]["columns"]) == 6
