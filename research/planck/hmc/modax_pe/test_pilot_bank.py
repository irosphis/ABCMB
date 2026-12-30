"""An offline pilot cannot change the target or turn into a live tangent producer."""

from hashlib import sha256
import json

import numpy as np
import pytest

from .chain_groups import production_work
from .pilot_bank import IDENTITY, check_scores, pack, read


def fixture(folder):
    log = {k: [] for k in IDENTITY}
    log.update(
        integrator="split",
        optics="shared",
        chains=16,
        diagnostic_precision=False,
        atomic_rates=True,
        lens_reconstruction=False,
        completed=8,
        block=8,
        pilot=dict(positions_sha256="pilot"),
        initial_joint={"first_s": 25.0},
        saha_panels=True,
    )
    (folder / "summary.json").write_text(json.dumps(log))
    rows = np.arange(16 * 27, dtype=float).reshape(16, 27)
    np.savez(folder / "metric.npz", x=rows)
    for i in range(0, 16, 4):
        np.savez(
            folder / f"columns_{i:02d}.npz",
            rows=rows[i : i + 4],
            c=np.zeros((4, 4, 2509)),
            jac=np.full((6, 4, 4, 2509), i + 1.0),
            parts=np.zeros((4, 4)),
            grad=rows[i : i + 4],
        )
    return log, rows


def test_bank_requires_digest_rows_and_target(tmp_path):
    log, rows = fixture(tmp_path)
    path = tmp_path / "pilot.npz"
    digest = pack(tmp_path, path)
    assert digest == sha256(path.read_bytes()).hexdigest()
    data, meta = read(path, digest, log, rows)
    assert meta["original_joint_s"] == 25.0
    assert data["jac"][5, 12, 3, -1] == 13
    check_scores(data, data["parts"], rows, np.ones(27))
    with pytest.raises(AssertionError):
        check_scores(data, data["parts"], rows + 1.0, np.ones(27))
    with pytest.raises(ValueError, match="SHA-256"):
        read(path, "b" * 64, log, rows)
    with pytest.raises(AssertionError):
        read(path, digest, log, rows[::-1])
    for key in ("pilot", "names", "scales", "center", "components", "endpoint_lowE"):
        with pytest.raises(ValueError, match="settings"):
            read(path, digest, {**log, key: None}, rows)
    with pytest.raises(FileExistsError):
        pack(tmp_path, path)


def test_restart_binds_content_instead_of_path(tmp_path):
    from types import SimpleNamespace
    from .continuation import contract

    base = tmp_path / "baseline"
    base.mkdir()
    coords = base / "positions"
    coords.write_bytes(b"coordinates")
    root = tmp_path / "prepared"
    other = tmp_path / "moved"
    root.write_bytes(b"pilot data")
    pin = sha256(root.read_bytes()).hexdigest()
    for name in ("initial", "metric"):
        np.savez(tmp_path / (name + ".npz"), x=np.arange(25))
    args = SimpleNamespace(
        pilot_bank=root, bank_sha256=pin, data=tmp_path, out=tmp_path, positions=coords
    )
    report = dict(pilot_bank=dict(sha256=pin))
    first = contract(args, report)
    root.rename(other)
    args.pilot_bank = other
    assert contract(args, report) == first
    grid = {"reference_sha256": "a" * 64, "setup_s": 10.0}
    bound = contract(args, dict(report, common_grid=grid))
    assert bound != first
    grid["setup_s"] = 20.0
    assert contract(args, dict(report, common_grid=grid)) == bound
    grid["reference_sha256"] = "b" * 64
    assert contract(args, dict(report, common_grid=grid)) != bound
    other.write_bytes(b"changed")
    with pytest.raises(ValueError, match="physical pilot bank"):
        contract(args, report)


def test_no_second_thermal_producer():
    counts = dict(calls=16, queued=8, crossing=0, ready=8, crossing_ready=0)
    report = dict(
        pilot_bank={"replayed": True},
        pilot_kicks=True,
        host_counters=[counts],
        steps=1,
        block=8,
        chain_groups=4,
        value_groups=2,
        series=[dict(host=[counts])],
    )
    stats = production_work(report)
    assert stats["endpoint"]["calls"] == 16 and stats["force"]["calls"] == 0
    report["series"][0]["host"].append(counts)
    with pytest.raises(ValueError, match="Unexpected producer"):
        production_work(report)


@pytest.mark.parametrize("size", (32, 64))
def test_wider_production_preserves_the_derivative_recipe(tmp_path, size):
    from .pilot_metric import pilot
    from .pilot_bank import for_population

    report, pilot_rows = fixture(tmp_path)
    names = list(map(str, range(27)))
    x = np.random.default_rng(912).normal(size=(96, 4, 27))
    x[:4] = pilot_rows.reshape(4, 4, 27)
    positions = tmp_path / "positions.npz"
    np.savez(positions, index=np.arange(96), x=x, parts=np.zeros((96, 4, 3)))
    report.update(names=names, pilot=pilot(positions, np.asarray, names, 16)[-1])
    (tmp_path / "summary.json").write_text(json.dumps(report))
    path = tmp_path / "bank.npz"
    pin = pack(tmp_path, path)
    rows, root, _, recipe = pilot(positions, np.asarray, names, size)
    np.testing.assert_allclose(root @ root.T, np.cov(x[size // 4 :].reshape(-1, 27), rowvar=False))
    live = dict(report, chains=size, pilot=recipe)
    arrays, meta = for_population(path, pin, live, rows, positions, np.asarray)
    assert arrays["jac"].shape[1] == 16 and meta["production_chains"] == size
    assert meta["source_pilot"]["samples"] == 368 and live["pilot"]["samples"] == 384 - size
    # A new active start cannot be substituted in the second group either.
    changed = rows.copy()
    changed[-1] = changed[1]
    with pytest.raises(AssertionError):
        for_population(path, pin, live, changed, positions, np.asarray)
    live["pilot"]["samples"] += 1
    with pytest.raises(ValueError, match="provenance"):
        for_population(path, pin, live, rows, positions, np.asarray)
