"""Recompute retained physical HMC positions with CLASS in an isolated CPU process."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from reference.samples import NAMES


def rounds(meta):
    """Use first-in-block retained skies after the quarter-chain discard."""
    if (
        meta["names"] != NAMES
        or meta["name"] != "modax"
        or meta["components"] != ["Plik", "Commander", "SimAll", "prior"]
        or meta["endpoint_lowE"] != "SimAll table"
        or meta["lens_reconstruction"]
        or meta["diagnostic_precision"]
        or meta["ode_precision"] != "double"
        or not meta.get("foreground")
        or meta.get("integrator", "verlet") not in ("verlet", "split")
        or meta["completed"] != meta["blocks"] * meta["block"]
        or meta["chains"] < 2
        or meta["blocks"] % 16
        or meta["blocks"] < 16
    ):
        raise ValueError("Need complete FP64-target physical HMC blocks with retained skies")
    return range(meta["blocks"] // 4, meta["blocks"])


def live_label(live):
    """Identify the integration and chemistry used in a direct 164-mode run."""
    methods = {
        ("weighted_response", "weighted164"): "band164",
        ("shared_response", "guarded164"): "guarded164",
    }
    suffix = methods.get((live["controller"], live["physical"]["name"]))
    if not suffix or type(live.get("passive_tau", False)) is not bool:
        raise ValueError("Inconsistent live response metadata")
    if "chemistry" in live:
        h = dict(helium="kvaerno3", hydrogen="rodas5p", dense="parallel")
        if live["chemistry"] == h:
            suffix += "-hydrogen"
        elif live["chemistry"] == dict(h, step_fraction_bits=8):
            suffix += "-binary"
        else:
            raise ValueError("Unknown live chemistry")
    if "response_optics" in live:
        if live["response_optics"] not in ("packed", "sources"):
            raise ValueError("Unknown live response optics")
        suffix += "-" + live["response_optics"]
    return "ABCMB-modax-direct-" + suffix


def live_rounds(meta):
    """Restrict the direct mixed-precision reference to completed live-band runs."""
    live = meta["live_band"]
    model = live["physical"]
    live_label(live)
    rotating = meta.get("integrator") == "live_rotation"
    if rotating and not (
        meta.get("retained_columns")
        and meta.get("separate_foreground")
        and not meta.get("pilot_kicks")
        and not meta.get("drift_queue")
        and 0 < meta.get("dt", 0) < np.pi
    ):
        raise ValueError("Invalid live rotation")
    if not (
        meta["name"] == "modax"
        and meta["names"] == NAMES
        and meta["components"] == ["Plik", "Commander", "SimAll", "prior"]
        and meta["endpoint_lowE"] == "SimAll table"
        and not meta["lens_reconstruction"]
        and (rotating or meta.get("integrator", "verlet") == "verlet")
        and meta["diagnostic_precision"]
        and meta["ode_precision"] == "single"
        and meta["endpoint_sky"] == "banded-live"
        and meta["foreground"] == 512
        and meta["steps"] == (1 if rotating else 3)
        and meta["seed"] == 821379
        and meta["block"] == 8
        and (meta["blocks"], meta["chains"]) in ((64, 8), (32, 32))
        and meta["completed"] == meta["block"] * meta["blocks"]
        and model["modes"] == 164
        and live["derivative"] == "live physical columns"
        and live["optics"]["compact_lensing"]["lmax"] == 3400
        and len(live["chi_sha256"]) == 64
        and not meta.get("pilot_bank")
    ):
        raise ValueError("Expected complete 164-mode direct HMC on groups of eight")
    return range(meta["blocks"] // 4, meta["blocks"])


def retained(folder, index, chains):
    """Keep the new foreground amplitudes even when the Hamiltonian proposal lost."""
    with (
        np.load(folder / f"block_{index:04d}.npz", allow_pickle=False) as raw,
        np.load(folder / f"sky_{index:04d}.npz", allow_pickle=False) as skies,
        np.load(folder / f"carry_{index - 1:04d}.npz", allow_pickle=False) as before,
    ):
        x, parts = raw["x"][0], raw["retained"][0]
        c = skies["c"][-1]
        if x.shape != (chains, 27) or parts.shape != (chains, 4) or c.shape != (chains, 4, 2509):
            raise ValueError("Unexpected physical dimensions")
        if not raw["fg_valid"][0].all() or not all(np.isfinite(t).all() for t in (x, parts, c)):
            raise ArithmeticError("Invalid stored rows")
        keep = raw["accepted"][0]
        change = raw["fg_accept"][0]
        previous = before["parts"]
        endpoint = np.where(keep[:, None], raw["parts"][0, -1], previous)
        np.testing.assert_array_equal(
            c, np.where(keep[:, None, None], skies["c"][-2], before["retained_c"])
        )
        np.testing.assert_array_equal(parts, np.where(change[:, None], raw["fg_raw"][0], endpoint))
        np.testing.assert_allclose(x[:, :9], skies["trial"][-1, :, :9], rtol=0, atol=1e-10)
        np.testing.assert_allclose(x[change], raw["fg_y"][0, change], rtol=0, atol=1e-10)
    return x, parts, c


def evaluate(model, rows, scores, skies):
    from control import score_supplied
    from verify_saved import normalization

    reference, spectra, costs, check = [], [], [], []
    constant = normalization()
    for x, terms, c in zip(rows, scores, skies, strict=True):
        start = time.perf_counter()
        posterior = model.logposterior(dict(zip(NAMES, x, strict=True)))
        cl = model.provider.get_Cl(ell_factor=False, units="FIRASmuK2")
        other = np.stack([cl[k][:2509] for k in ("tt", "ee", "bb", "te")])
        costs.append(time.perf_counter() - start)
        result = np.array([*posterior.loglikes, sum(posterior.logpriors)])
        if not np.isfinite(result).all() or not np.isfinite(other).all():
            raise ArithmeticError("Invalid CLASS evaluation")
        np.testing.assert_allclose(score_supplied(model, x, other), result[:3], rtol=0, atol=1e-9)
        error = np.r_[score_supplied(model, x, c), result[3] - constant] - terms
        np.testing.assert_allclose(error, 0.0, rtol=0, atol=1e-8)
        check.append(error)
        reference.append(result)
        spectra.append(other)
    return dict(
        x=rows,
        abcmb=scores,
        sky=skies,
        cobaya=np.stack(reference),
        c=np.stack(spectra),
        elapsed=np.array(costs),
        replay=np.stack(check),
    )


def describe(folder):
    from paired_posterior import summarize

    report = summarize(folder)
    paths = sorted(folder.glob("row_*.npz"))
    if report["used_per_chain"] != len(paths):
        raise ValueError("Do not silently truncate a partial run")
    ell = np.arange(2509)
    band = (ell * (ell + 1) / (2 * np.pi))[None, None, 2:]
    values, replay = [], []
    for path in paths:
        with np.load(path, allow_pickle=False) as row:
            values.append((row["c"] - row["sky"])[..., 2:] * band)
            replay.append(row["replay"])
    diff = np.concatenate(values, 0)
    report["max_score_replay_difference"] = np.abs(np.concatenate(replay, 0)).max(0).tolist()
    report["Dl_uK2"] = {}
    for j, name in enumerate(("TT", "EE", "BB", "TE")):
        a = diff[:, j]
        report["Dl_uK2"][name] = dict(
            max_abs=float(abs(a).max()),
            rms=float(np.mean(a**2) ** 0.5),
            max_at_ell=int(abs(a).max(0).argmax() + 2),
        )
    return report


def compare(source, data, out):
    from control import check_model, config, get_model

    meta = json.loads((source / "summary.json").read_text())
    blocks = rounds(meta)
    settings = config(data)
    out.mkdir(exist_ok=True, parents=True)
    desc = dict(
        names=NAMES,
        first=1 + meta["block"] * blocks.start,
        stride=meta["block"],
        theory=settings["theory"],
        components=list(settings["likelihood"]),
        chains=meta["chains"],
        stream_sha256=meta["stream_sha256"],
        seed=meta["seed"],
        integrator=meta.get("integrator", "verlet"),
        steps=meta["steps"],
        inner_steps=meta.get("inner_steps", 1),
    )
    saved = out / "config.json"
    if saved.exists() and json.loads(saved.read_text()) != desc:
        raise ValueError("Changed stream or reference settings")
    saved.write_text(json.dumps(desc, indent=2, allow_nan=False) + "\n")
    model = get_model(settings)
    try:
        check_model(model)
        for i in blocks:
            x, abc, c = retained(source, i, meta["chains"])
            r = i * meta["block"] + 1
            path = out / f"row_{r:06}.npz"
            if path.exists():
                with np.load(path, allow_pickle=False) as old:
                    for name, array in (("x", x), ("abcmb", abc), ("sky", c)):
                        np.testing.assert_array_equal(old[name], array)
                continue
            values = evaluate(model, x, abc, c)
            tmp = path.with_suffix(".part")
            with tmp.open("wb") as f:
                np.savez(f, **values)
            tmp.replace(path)
            print("Retained round", r, "CLASS seconds", float(values["elapsed"].sum()), flush=True)
    finally:
        model.close()
    report = describe(out)
    (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report["used_per_chain"], report["centered_rms"], report["kish_fraction"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    compare(**vars(parser.parse_args()))
