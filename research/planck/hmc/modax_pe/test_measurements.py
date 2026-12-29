"""Check launch multiplicities, selector exclusions, and linked direct runs."""

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from .choose import choose
from .compare import live, summary


def timing():
    return dict(start=1.0, end=2.0, first_s=0.5, median_s=0.3, warm_s=[0.3], peak_bytes=1024**2)


def telemetry():
    return np.array([[0.0, 99.0], [1.2, 12.0], [1.8, 24.0], [3.0, 120.0]])


def test_width_suite_selects_matching_late_control(tmp_path):
    """Record launch arguments without starting an integration or using a GPU."""
    suite = Path(__file__).with_name("widths.sh").resolve()
    script = """
set -eu
root=$PWD
upstream=test
PLANCK_DATA=test
mkdir -p scratch/packed out/drop out/score out/livemodax
printf data >scratch/packed/dual.npz
printf data >out/drop/dual.npz
printf data >out/score/drop_dual.npz
printf data >out/livemodax/shared_dual.npz
native() { echo 0 >"$1.exit"; }
python() { if [[ "$2" = modax_pe.choose ]]; then echo 2; fi; }
run() { echo 0 >"$1.exit"; echo "$@" >"$1.args"; }
source "$1"
"""
    subprocess.run(["bash", "-c", script, "test", str(suite)], cwd=tmp_path, check=True)
    for key, count in (("capped", 4), ("pair", 2), ("solo", 1), ("drop", 2), ("cap32", 4)):
        args = (tmp_path / f"{key}.args").read_text().split()
        assert int(args[args.index("--max-directions-per-thread") + 1]) == count
        assert ("--drop-frozen" in args) == (key == "drop")
        assert ("single" in args) == (key == "cap32")
    live_args = (tmp_path / "livemodax.args").read_text().split()
    assert "--drop-frozen" in live_args
    assert live_args[live_args.index("--width") + 1] == "2"


@pytest.mark.parametrize("subset", ("resident", "all"))
@pytest.mark.parametrize("missing", (True, False))
def test_precision_sets_up_and_checks_scaling_rows(tmp_path, subset, missing):
    suite = Path(__file__).with_name("precision.sh")
    script = r"""
set -eu
native() {
    [[ " $* " == *" --scale-time 1410 "* ]] || exit 62
    mkdir -p scratch/{packed,batches}
    echo input >scratch/packed/dual.npz
    for file in scratch/batches/{0,1}_{1,2,3}.npz; do echo input >"$file"; done
    if [[ $miss == True ]]; then rm scratch/batches/0_1.npz; fi
    echo 0 >cuda.exit
}
mcmd() {
    if [[ "$1" == late ]]; then
        echo "$*" >late.args
        echo 0 >late.exit
    fi
}
run() {
    if [[ "$1" == score ]]; then exit 0; fi
}
miss=$2
PLANCK_DATA=test
source "$1"
"""
    p = subprocess.run(
        ["bash", "-c", script, "test", str(suite), str(missing), "-", subset], cwd=tmp_path
    )
    assert p.returncode == (2 if missing else 0)
    args = tmp_path / "late.args"
    if missing:
        assert not args.exists()
    else:
        options = args.read_text().split()
        assert "--scan-large" in options
        assert ("--no-fd" in options) == (subset == "resident")


def test_count_copies_without_counting_padding_as_trajectories():
    launch = dict(
        grid=(25, 1, 1),
        block=(32, 1, 1),
        multiprocessors=40,
        threads_per_sm=1024,
        copies_per_mode=2,
    )
    result = summary(dict(evolution=timing(), launch=launch, attempts=158), telemetry())
    assert result["attempts_including_copies"] == 316
    assert result["threads_in_grid"] == 800
    assert result["threads_over_sm_capacity"] == 800 / 40960
    assert result["board_peak_sample_MiB"] == 24.0
    assert result["jax_peak_so_far_MiB"] == 1.0


def test_skip_incomplete_or_failed_launches(tmp_path):
    names = ["short", "bad", "ok", "slower", "no_data"]
    for key, width, elapsed in zip(
        names, [1, 2, 2, 4, 1], [0.01, 0.1, 0.7, 1.1, 0.08], strict=True
    ):
        folder = tmp_path / key
        folder.mkdir()
        d = dict(
            options=dict(compact=True, drop_frozen=False, max_directions_per_thread=width),
            precision="double",
            kernel=dict(max_step=0.03),
            calls=dict(dual=dict(evolution=dict(median_s=elapsed))),
        )
        if key != "short":
            d.update(end=1.0)
        if key == "bad":
            d["calls"]["dual"]["invalid"] = [[1, 3]]
        if key != "no_data":
            np.savez(folder / "dual.npz", status=np.array([0]))
        (folder / "summary.json").write_text(json.dumps(d))
    assert choose(tmp_path, names) == 2
    with pytest.raises(RuntimeError, match="successful"):
        choose(tmp_path, names[:2])


def test_match_clocks_and_staged_runs(tmp_path):
    rows = np.zeros((2, 27))
    cube = np.ones((2, 4, 2509))
    baseline = dict(parts=np.zeros((2, 4)), rows=rows, c=cube)
    for name, backend, shift in [("livecuda", "cuda", 0.0), ("livemodax", "modax", 0.05)]:
        folder = tmp_path / name
        folder.mkdir()
        d = dict(
            backend=backend,
            device="test",
            options=dict(drop_frozen=False, max_directions_per_thread=2),
            scales=np.ones(27).tolist(),
            setup_s=1.0,
            calls={},
        )
        for key, change in [("native_value", 0.0), ("shared_value", 0.1)]:
            values = dict(baseline)
            values["parts"] = np.zeros((2, 4))
            values["parts"][:, 1] = shift + change
            d["calls"][key] = dict(
                total=timing(), last_stages_s=[0.1] * 3, parts=values["parts"].tolist()
            )
            np.savez(folder / (key + ".npz"), **values)
        (folder / "summary.json").write_text(json.dumps(d))
    a = live(tmp_path, telemetry(), np.ones(27), {"pair": {"value": baseline}})
    c = a["methods"]["livemodax"]["calls"]["native_value"]
    np.testing.assert_allclose(c["vs_serialized"]["delta_loglike"], 0.05)
    for key, v in a["pairs"].items():
        np.testing.assert_allclose(v["delta_loglike"], 0.1 if "native_to_shared" in key else 0.05)
    assert len(a["pairs"]) == 4


def test_warp_padding_and_empty_intervals():
    from .lanes import summarize

    # Two cosmologies with nine modes, each repeated twice. Descending k
    # places the single nonzero short interval in the partial second warp.
    work = np.zeros((2, 9, 4, 3), dtype=np.int32)
    work[:, :, 0, :] = (2, 1, 3)
    work[0, 0, 2, :] = (1, 0, 1)
    stats = np.zeros((2, 9, 4), dtype=np.int32)
    stats[..., 1] = work[..., :2].sum((-2, -1))
    stats[..., 2] = 1
    stats[..., 3] = 500
    launch = dict(
        block=(32, 1, 1), grid=(2, 1, 1), multiprocessors=40, threads_per_sm=1024, copies_per_mode=2
    )
    report = summarize(work, stats, launch)
    assert report["loop_lane_fill"] == [36 / 64, None, 2 / 32, None]
    assert report["iterations_including_copies"] == [108, 0, 2, 0]
    assert report["padding"] == 28
    assert report["nonempty_warps"] == [2, 0, 1, 0]
    assert report["max_fraction_sms_with_block"] == 0.05
    with pytest.raises(ValueError, match="geometry"):
        summarize(work, stats, dict(launch, copies_per_mode=1))


def test_incomplete_large_batch_survives_as_a_partial_result(tmp_path):
    from .compare import completion

    record = dict(
        end=1.0, scaling={f"{mode}_{b}": {} for b in (1, 4, 8) for mode in ("value", "dual")}
    )
    out = tmp_path / "out"
    assert completion(out, "modax", record)["completed"]
    del record["scaling"]["dual_8"]
    assert completion(out, "modax", record)["missing_batch_calls"] == ["dual_8"]
    (tmp_path / "run").mkdir()
    (tmp_path / "run" / "modax.exit").write_text("1\n")
    result = completion(out, "modax", record)
    assert result["primary_finished"] and not result["completed"] and result["exit_code"] == 1


def test_precision_suite_keeps_the_failed_control_separate(tmp_path):
    """Check process isolation and settings without a GPU."""
    suite = Path(__file__).with_name("precision.sh").resolve()
    script = """
set -eu
PLANCK_DATA=test
mkdir -p scratch/packed scratch/batches out/score
printf data >scratch/packed/dual.npz
for file in scratch/batches/{0,1}_{1,2,3}.npz; do printf data >"$file"; done
printf data >out/score/split32_dual.npz
printf data >out/score/late32_dual.npz
record() { echo 0 >"$1.exit"; echo "$@" >"$1.args"; }
native() { record "$@"; }
mcmd() { record "$@"; if [[ "$1" = cap32 ]]; then echo 1 >cap32.exit; fi; }
run() { record "$@"; }
source "$1"
"""
    subprocess.run(["bash", "-c", script, "test", str(suite)], cwd=tmp_path, check=True)
    assert (tmp_path / "cap32.exit").read_text().strip() == "1"
    for name in ("cap32", "split32", "capped", "late", "late32", "factors", "split64"):
        argv = (tmp_path / f"{name}.args").read_text().split()
        assert argv[2] == "0.03"
        assert ("--split-quotients" in argv) == (name in ("split32", "late32", "split64"))
        assert ("--single-factors" in argv) == (name == "factors")
        assert ("single" in argv) == (name in ("cap32", "split32", "late32"))
        reduced = name in ("late", "late32", "factors")
        assert ("--drop-frozen" in argv) == reduced
        assert int(argv[argv.index("--max-directions-per-thread") + 1]) == (1 if reduced else 4)


@pytest.mark.parametrize("fixed", [True, False])
def test_probe_before_tracing(monkeypatch, fixed):
    from . import diffrax_control as native

    batch = (np.arange(2), {"physical": np.ones((2, 6))})
    ready = object()
    probes = []

    class Unprepared:
        def probe_structure(self, z, batched):
            assert z is batch and batched is True
            probes.append(1)
            return ready

    original = Unprepared()
    method = "fixediter_kvaerno5" if fixed else "kvaerno5"

    def build(root, pe, name):
        assert name == method
        return original

    monkeypatch.setattr(native, "native_evolver", build)
    report = {}
    selected = native.prepare_native("source", None, method, batch, report)
    assert selected is (ready if fixed else original)
    assert len(probes) == int(fixed)
    assert ("probe_s" in report) == fixed


@pytest.mark.parametrize("mode", ["", "restart"])
def test_live_suite_matches_clocks_and_separates_caches(tmp_path, mode):
    script = """
set -eu
root=$PWD
upstream=test
PLANCK_DATA=test
python() { test "$2" = modax_pe.step_limit; }
run() {
    mkdir -p out/"$1"
    echo 0 >"$1.exit"
    echo "$@" >"$1.args"
    echo "$JAX_COMPILATION_CACHE_DIR" >"$1.path"
    printf data >out/"$1"/native_value.npz
    printf data >out/"$1"/native_dual.npz
}
source "$1"
"""
    suite = Path(__file__).with_name("live.sh").resolve()
    subprocess.run(
        ["bash", "-c", script, "test", str(suite), "", "", mode], cwd=tmp_path, check=True
    )
    paths = set()
    for name in ("cuda", "modax", "upstream", "diffrax"):
        args = (tmp_path / f"live{name}.args").read_text().split()
        assert args[args.index("--backend") + 1] == name and "--native-only" in args
        assert ("--upstream" in args) == (name in ("upstream", "diffrax"))
        assert ("--drop-frozen" in args) == (name == "modax")
        assert args[args.index("--warm") + 1] == "3"
        paths.add((tmp_path / f"live{name}.path").read_text())
    assert len(paths) == 4
    for name in ("cuda", "modax", "upstream", "diffrax"):
        again = tmp_path / f"reopen{name}.path"
        assert again.is_file() == (mode == "restart" and name in ("cuda", "modax"))
        if again.is_file():
            assert again.read_text() == (tmp_path / f"live{name}.path").read_text()


@pytest.mark.parametrize("fault", ["", "widecuda", "widemodax"])
def test_wide_backends_share_a_pool_policy_and_preserve_errors(tmp_path, fault):
    suite = Path(__file__).with_name("wide.sh").resolve()
    script = """
set -eu
root=$PWD
PLANCK_DATA=test
printf data > positions.npz
python() { test "$2" = modax_pe.step_limit; }
run() {
    echo "$XLA_PYTHON_CLIENT_ALLOCATOR" >"$1.mode"
    if [[ $1 = "$fault" || $1 = probe ]]; then
        echo 139 > "$1.exit"
    else
        echo 0 > "$1.exit"
    fi
}
fault=$2
source "$1"
"""
    result = subprocess.run(
        ["bash", "-c", script, "test", str(suite), fault, "wide", "positions.npz", "probe"],
        cwd=tmp_path,
        check=False,
    )
    assert result.returncode == (4 if fault else 0)
    assert (tmp_path / "probe.exit").read_text().strip() == "139"
    assert (tmp_path / "probe.mode").read_text().strip() == "platform"
    for tag in ("widecuda", "widemodax"):
        assert (tmp_path / f"{tag}.mode").read_text().strip() == "bfc"
        assert int((tmp_path / f"{tag}.exit").read_text()) == (139 if tag == fault else 0)
