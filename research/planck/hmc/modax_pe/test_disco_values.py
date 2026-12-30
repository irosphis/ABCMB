"""Check row provenance, optical convention, cost split and conditional DISCO coverage."""

import json

import numpy as np
import pytest

from .disco_values import check, digest, load, read, value_point


def test_midpoint_substitution():
    x = np.random.default_rng(2).normal(size=(16, 27))
    z = np.linspace(6.0, 9.0, 16)
    p = value_point(x, z)
    np.testing.assert_array_equal(p[:, 3], z)
    kept = [0, 1, 2, 4, 5]
    np.testing.assert_array_equal(p[:, kept], x[:, kept])
    assert not np.shares_memory(p, x)
    for bad in (z[:15], z[:, None], z * 0, z + np.nan, z + 50):
        with pytest.raises(ValueError):
            value_point(x, bad)


def test_read_and_audit(tmp_path):
    folder = tmp_path / "disco"
    folder.mkdir()
    rows = np.random.default_rng(0).normal(size=(2, 16, 27))
    recorded = np.zeros((2, 16, 4))
    abc = dict(
        batch=16,
        completed=2,
        names=["param"],
        device="card",
        jax="library",
        input_sha256=digest(rows),
        stream_sha256="digest",
        rounds=[97],
        lens_reconstruction=False,
        components=["a", "b", "c", "prior"],
        end=10.0,
        calls={},
    )
    log = dict(
        abc,
        name="disco-values",
        supplied="ABCMB midpoint",
        start=11.0,
        end=13.0,
        precision="single",
        kernel={"max_step": None},
        calls={},
        modes=164,
        times=600,
        ell_nodes=100,
        transfer_modes=701,
        lmax=3000,
        ode="model",
        packages={},
        gathers="",
        setup_s=0.0,
    )
    pp = []
    for i, x in enumerate(rows):
        z = np.linspace(5, 8, 16) + i
        abc["calls"][str(i)] = {"z_reion": z.tolist()}
        np.savez(tmp_path / f"moving_{i:03d}.npz", rows=x, recorded=recorded[i])
        y, point, anchor = read(tmp_path, abc, i)
        np.testing.assert_array_equal(y, x)
        np.testing.assert_array_equal(point[:, 3], z)
        pp.append(point)
        c = np.zeros((16, 4, 2509))
        c[..., 2] = i
        parts = anchor.copy()
        parts[:, 0] = i - 1
        log["calls"][str(i)] = dict(
            ode_s=0.5 + i, project_score_s=0.3, c_sha256=digest(c), parts_sha256=digest(parts)
        )
        np.savez(
            folder / f"value_{i:03d}.npz", rows=x, recorded=anchor, c=c, parts=parts, point=point
        )
    log["point_sha256"] = digest(np.stack(pp))
    (folder / "summary.json").write_text(json.dumps(log))
    trace = np.array([[4, 1000], [12, 50], [14, 800]])

    def result():
        return load(tmp_path, abc, rows, recorded, trace, skip=1)

    sky, terms, cost, detail = result()
    np.testing.assert_array_equal(sky[:, 0, 0, 2], [0, 1])
    np.testing.assert_array_equal(terms[:, 0, 0], [-1, 0])
    assert detail["peak_MiB"] == 50
    assert cost["warm_calls"] == 1 and cost["first_ode_s"] == 0.5
    assert cost["total_s"] == pytest.approx(1.8)
    assert cost["projection_with_score_s"] == 0.3
    abc["calls"]["0"]["z_reion"].reverse()
    with pytest.raises(AssertionError):
        result()
    abc["device"] = "another card"
    with pytest.raises(ValueError):
        result()
    parts[0, 3] += 1
    with pytest.raises(AssertionError):
        check(c, parts, anchor)
    c[0, 0, 1] = 1
    with pytest.raises(ArithmeticError):
        check(c, parts, anchor)
