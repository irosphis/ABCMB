"""Verify driver choices and hard failures without importing the GPU runtime."""

import hashlib
import json
import os
import subprocess
import sys

import pytest

from . import physical_run as runner


def test_headless_child_leaves_notebook_backend_unchanged(tmp_path, monkeypatch):
    inline = "module://matplotlib_inline.backend_inline"
    monkeypatch.setenv("MPLBACKEND", inline)
    env = runner.environment(tmp_path, False, 0)
    assert env["MPLBACKEND"] == "Agg"
    assert os.environ["MPLBACKEND"] == inline


@pytest.mark.parametrize("schedule", tuple(runner.SEEDS))
def test_schedules_have_one_force_and_one_endpoint_policy(schedule):
    f = runner.flags(schedule, 16)
    assert f[f.index("--blocks") + 1] == "16"
    assert int(f[f.index("--seed") + 1]) == runner.SEEDS[schedule]
    assert f[f.index("--foreground") + 1] == "512"
    assert ("--split" in f) == ("--modax-endpoint" in f) == (schedule != "direct")
    assert ("--separate-foreground" in f) == (schedule in ("core", "optical", "response"))
    assert ("--pilot-kicks" in f) == (schedule == "response")
    if schedule == "response":
        assert "--interleave" not in f and "--grid-kicks" not in f and "--prefetch" in f
    if schedule == "optical":
        assert "--tau-kick" in f and "--source-window" not in f
    if schedule in ("optimized", "core", "response"):
        assert f[:6] == [
            "--split",
            "--selected-saves",
            "--stage-storage",
            "--source-window",
            "--directed",
            "--chains",
        ]


def test_no_install_no_device_in_preparation(tmp_path, monkeypatch):
    bank = tmp_path / "positions"
    bank.write_bytes(b"pilot")
    h = hashlib.sha256()
    h.update(b"values\0" + hashlib.sha256(b"data").digest())
    data = tmp_path / "baseline/plc_3.0/test"
    data.mkdir(parents=True)
    item = data / "values"
    item.write_bytes(b"data")
    monkeypatch.setattr(runner, "PILOT_SHA", runner.digest(bank))
    monkeypatch.setattr(runner, "LIKELIHOODS", {"test": h.hexdigest()})
    work = tmp_path / "experiment"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "runner",
            "core",
            str(work),
            "--positions",
            str(bank),
            "--data",
            str(tmp_path),
            "--blocks",
            "3",
            "--seed",
            "53",
            "--prepare-only",
        ],
    )
    runner.main()
    spec = json.loads((work / "invocation.json").read_text())
    assert spec["sampler"][2] == str(tmp_path)
    assert "53" in spec["sampler"]
    assert not (work / "out").exists()
    sys.argv.append("--live-band")
    with pytest.raises(SystemExit):
        runner.main()
    sys.argv[1] = "direct"
    runner.main()
    live = json.loads((work / "invocation.json").read_text())
    assert live["preset"] == "live164"
    assert live["sampler"][4:6] == ["band-hmc", str(bank.resolve())]
    assert live["sampler"][6:] == "--steps 3 --dt .40 --seed 53 --blocks 3 --block 8".split()
    sys.argv.extend(["--response-optics", "sources"])
    runner.main()
    reduced = json.loads((work / "invocation.json").read_text())
    assert reduced["sampler"][-2:] == ["--response-optics", "sources"]
    del sys.argv[-2:]
    sys.argv.extend(["--chains", "32"])
    runner.main()
    live = json.loads((work / "invocation.json").read_text())
    assert live["sampler"][-2:] == ["--chains", "32"]
    sys.argv.extend(["--live-rotation", "--warm-frame", "8"])
    with pytest.raises(SystemExit):  # Three blocks leave fewer than eight warmup rounds.
        runner.main()
    sys.argv[sys.argv.index("--blocks") + 1] = "32"
    sys.argv[-1] = "48"
    runner.main()
    proposal = json.loads((work / "invocation.json").read_text())["sampler"]
    assert proposal.count("--live-rotation") == 1
    assert proposal[proposal.index("--steps") + 1] == "1"
    assert proposal[proposal.index("--dt") + 1] == "1.5707963267948966"
    assert proposal[proposal.index("--warm-frame") + 1] == "48"
    sys.argv.extend(["--drift-queue", "apply"])
    with pytest.raises(SystemExit):
        runner.main()
    del sys.argv[-5:]
    sys.argv[sys.argv.index("--blocks") + 1] = "3"
    sys.argv.extend(["--passive-tau", "measure"])
    runner.main()
    live = json.loads((work / "invocation.json").read_text())
    assert live["sampler"][-2:] == ["--passive-tau", "measure"]
    sys.argv.extend(["--drift-queue", "measure", "--shared-steps", "--thermal-rodas", "hydrogen"])
    runner.main()
    hybrid = json.loads((work / "invocation.json").read_text())["sampler"]
    assert hybrid.count("--shared-steps") == hybrid.count("--drift-queue") == 1
    assert hybrid[hybrid.index("--thermal-rodas") + 1] == "hydrogen"
    sys.argv[-1] = "binary"
    runner.main()
    binary = json.loads((work / "invocation.json").read_text())["sampler"]
    assert binary[binary.index("--thermal-rodas") + 1] == "binary"
    sys.argv[-1] = "all"
    with pytest.raises(SystemExit):
        runner.main()
    assert hybrid[hybrid.index("--drift-queue") + 1] == "measure"
    del sys.argv[-5:]
    sys.argv[-3] = "8"
    with pytest.raises(SystemExit):
        runner.main()
    sys.argv[-1] = "apply"
    runner.main()
    del sys.argv[-2:]
    sys.argv[-1] = "64"
    with pytest.raises(SystemExit):
        runner.main()
    del sys.argv[-2:]
    sys.argv.append("--multiple-try")
    with pytest.raises(SystemExit):
        runner.main()
    del sys.argv[-2:]
    sys.argv.extend(["--multiple-try", "--foreground-means"])
    for mode in runner.SEEDS:
        sys.argv[1] = mode
        runner.main()
        sampler = json.loads((work / "invocation.json").read_text())["sampler"]
        assert (
            sampler.count("--multiple-try")
            == sampler.count("--foreground")
            == sampler.count("--foreground-means")
            == 1
        )
        assert ("--column-pullback" in sampler) == (mode == "direct")
    sys.argv[1] = "core"
    del sys.argv[-2:]
    sys.argv.extend(["--adaptive-followers", "--sweep-limber"])
    runner.main()
    proposal = json.loads((work / "invocation.json").read_text())["sampler"]
    assert proposal.count("--sweep-limber") == 1
    assert "--source-window" not in proposal
    assert proposal.index("--adaptive-followers") + 1 == proposal.index("--directed")
    sys.argv[1] = "response"
    with pytest.raises(SystemExit):
        runner.main()
    sys.argv[-2:] = ["--sweep-limber"]
    with pytest.raises(SystemExit):
        runner.main()
    sys.argv.pop()
    sys.argv[1] = "core"
    derivatives = tmp_path / "derivatives.npz"
    derivatives.write_bytes(b"test derivative data")
    pin = runner.digest(derivatives)
    command = list(sys.argv) + [
        "--pilot-bank",
        str(derivatives),
        "--bank-sha256",
        pin,
        "--endpoint-sky",
        "crossing",
    ]
    monkeypatch.setattr(sys, "argv", command)
    with pytest.raises(SystemExit):
        runner.main()
    command[1] = "response"
    runner.main()
    frozen = json.loads((work / "invocation.json").read_text())
    assert frozen["sha256"]["pilot_bank"] == pin
    flags = frozen["sampler"]
    assert flags[flags.index("--endpoint-sky") + 1] == "crossing"
    assert flags[flags.index("--pilot-bank") + 1] == str(derivatives)
    command.extend(["--wide-endpoint", "--linear-response"])
    runner.main()
    wide = json.loads((work / "invocation.json").read_text())["sampler"]
    assert wide[wide.index("--chain-groups") + 1] == "2"
    assert "--join-values" in wide and "--prefetch" not in wide
    assert "--linear-response" in wide
    command.append("--multiple-try")
    runner.main()
    assert "--multiple-try" in json.loads((work / "invocation.json").read_text())["sampler"]
    command.pop()
    command.append("--single-tables")
    with pytest.raises(SystemExit):
        runner.main()
    command.pop()
    command.append("--common-grid")
    with pytest.raises(SystemExit):
        runner.main()
    command[command.index("--endpoint-sky") + 1] = "ordered-combined"
    runner.main()
    assert "--common-grid" in json.loads((work / "invocation.json").read_text())["sampler"]
    command.append("--single-tables")
    runner.main()
    flags = json.loads((work / "invocation.json").read_text())["sampler"]
    assert "--common-grid" in flags and "--single-tables" in flags
    for trial in ("dss", "sss"):
        command.extend(["--phase-precision", trial])
        runner.main()
        recipe = json.loads((work / "invocation.json").read_text())["sampler"]
        assert recipe[6:9] == ["--split", "--selected-saves", "--chains"]
        assert recipe[recipe.index("--phase-precision") + 1] == trial
        for endpoint in ("ordered-combined", "ordered-offset", "ordered-offset-batch"):
            command[command.index("--endpoint-sky") + 1] = endpoint
            command.extend(["--primary-spline", "quintic"])
            runner.main()
            paired = json.loads((work / "invocation.json").read_text())["sampler"]
            assert paired[paired.index("--phase-precision") + 1] == trial
            assert paired[paired.index("--primary-spline") + 1] == "quintic"
            assert paired[paired.index("--endpoint-sky") + 1] == endpoint
            if endpoint == "ordered-offset-batch":
                for options in (
                    ("--panel-opacity",),
                    ("--thermal-lu",),
                    ("--panel-opacity", "--thermal-lu"),
                    ("--fp32-source-products",),
                    ("--fp32-source-products", "--time-panels"),
                    ("--panel-opacity", "--thermal-lu", "--fp32-source-products"),
                    (
                        "--panel-opacity",
                        "--thermal-lu",
                        "--thermal-batches",
                        "--fp32-source-products",
                    ),
                ):
                    command.extend(options)
                    runner.main()
                    probe = json.loads((work / "invocation.json").read_text())["sampler"]
                    for flag in (
                        "--panel-opacity",
                        "--thermal-lu",
                        "--thermal-batches",
                        "--fp32-source-products",
                        "--time-panels",
                    ):
                        assert probe.count(flag) == int(flag in options)
                    del command[-len(options) :]
                if trial == "sss":
                    command.extend(["--evolution-profile", "direct164"])
                    runner.main()
                    direct = json.loads((work / "invocation.json").read_text())["sampler"]
                    assert direct[direct.index("--evolution-profile") + 1] == "direct164"
                    command[-1] = "combined164"
                    runner.main()
                    new = json.loads((work / "invocation.json").read_text())["sampler"]
                    assert new[new.index("--evolution-profile") + 1] == "combined164"
                    assert new == ["combined164" if x == "direct164" else x for x in direct]
                    assert new[new.index("--projection-profile") + 1] == "disco"
                    assert new[6:9] == ["--split", "--selected-saves", "--chains"]
                    assert "--thermal-rodas" not in new
                    command.append("--thermal-rodas")
                    with pytest.raises(SystemExit):
                        runner.main()
                    command.extend(["--panel-opacity", "--thermal-lu", "--thermal-batches"])
                    runner.main()
                    rodas = json.loads((work / "invocation.json").read_text())["sampler"]
                    assert rodas.count("--thermal-rodas") == 1
                    command.insert(command.index("--thermal-rodas") + 1, "hydrogen")
                    runner.main()
                    hybrid = json.loads((work / "invocation.json").read_text())["sampler"]
                    assert hybrid[hybrid.index("--thermal-rodas") + 1] == "hydrogen"
                    del command[-7:]
            del command[-2:]
        command[command.index("--endpoint-sky") + 1] = "ordered-combined"
        assert not set(("--source-window", "--stage-storage", "--directed")).intersection(recipe)
        del command[-2:]
    command.pop()
    command.extend(["--phase-precision", "dss"])
    with pytest.raises(SystemExit):
        runner.main()
    del command[-3:]
    command.extend(["--chains", "32"])
    for width in (16, 8):
        command.append("--pipeline-rounds")
        if width == 16:
            runner.main()
            assert (
                "--pipeline-rounds" in json.loads((work / "invocation.json").read_text())["sampler"]
            )
        else:
            with pytest.raises(SystemExit):
                runner.main()
        command.pop()
        runner.main()
        pop = json.loads((work / "invocation.json").read_text())["sampler"]
        assert pop[pop.index("--chains") + 1] == "32"
        assert pop[pop.index("--chain-groups") + 1] == str(64 // width)
        assert pop.count("--prefetch") == 1
        assert ("--linear-response" in pop) == (width == 16)
        if width == 16:
            del command[-4:-2]
    command[-1] = "64"
    command.extend(
        [
            "--endpoint-rows",
            "32",
            "--pipeline-rounds",
            "measure",
            "--endpoint-sky",
            "spin-grouped",
            "--multiple-try",
        ]
    )
    runner.main()
    expanded = json.loads((work / "invocation.json").read_text())["sampler"]
    assert expanded[expanded.index("--chains") + 1] == "64"
    assert expanded[expanded.index("--chain-groups") + 1] == "4"
    assert expanded[expanded.index("--endpoint-sky") + 1] == "spin-grouped"
    assert expanded.count("--prefetch") == 1
    command.extend(["--primary-spline", "quintic"])
    runner.main()
    changed = json.loads((work / "invocation.json").read_text())["sampler"]
    assert changed[changed.index("--primary-spline") + 1] == "quintic"
    del command[-2:]
    command.append("--wide-endpoint")
    with pytest.raises(SystemExit):
        runner.main()
    del command[-8:]
    command[-1] = "8"
    with pytest.raises(SystemExit):
        runner.main()
    del command[-2:]
    derivatives.write_bytes(b"changed derivative data")
    with pytest.raises(SystemExit):
        runner.main()
    command[:] = command[:-6]
    command.append("--wide-endpoint")
    with pytest.raises(SystemExit):
        runner.main()
    command.pop()
    command.extend(["--chains", "32"])
    with pytest.raises(SystemExit):
        runner.main()
    del command[-2:]
    item.write_bytes(b"modified")
    with pytest.raises(ValueError, match="component"):
        runner.main()
    with pytest.raises(ValueError, match="checksum"):
        runner.data_directory(work, None, item)


@pytest.mark.parametrize("fail", [False, True])
def test_board_selected_by_uuid_and_failure_propagation(tmp_path, fail):
    # Substitute a shell fixture for the two nvidia-smi invocations.
    script = tmp_path / "nvidia-smi"
    script.write_text("""#!/bin/sh
case "$*" in
*--query-gpu=uuid*) printf 'uuid, name\\nGPU-test, test\\n';;
*) exec sleep 90;;
esac
""")
    script.chmod(0o700)
    env = dict(os.environ, PATH=f"{tmp_path}:" + os.environ["PATH"])
    command = [
        sys.executable,
        "-c",
        f"import os; assert os.environ['CUDA_VISIBLE_DEVICES']=='GPU-test'; raise SystemExit({int(fail)})",
    ]
    if fail:
        with pytest.raises(subprocess.CalledProcessError):
            runner.monitor(tmp_path, env, 0, command)
    else:
        runner.monitor(tmp_path, env, 0, command)
    assert (tmp_path / "out/gpu_samples.csv").exists()
