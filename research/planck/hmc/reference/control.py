"""Independent Cobaya and CLASS evaluation in a separate CPU environment."""

import argparse
import json
import os
from pathlib import Path
import time

os.environ["CLIPY_NOJAX"] = "1"

import numpy as np
from cobaya.model import get_model

HERE = Path(__file__).resolve().parent
FIXTURE = json.loads((HERE.parent/"stage/points.json").read_text())
SPEC = json.loads((HERE.parents[1]/"nuisance.json").read_text())
COSMO = ("omega_b", "omega_c", "h", "tau", "ln1e10As", "ns")
NAMES = [*COSMO, *(k for k, v in SPEC.items() if "prior" in v)]
LIMITS = ((.015, .030), (.06, .20), (.50, .90), (.01, .15), (2.70, 3.40), (.85, 1.10))
LIKES = {
    "planck_2018_highl_plik.TTTEEE": "hi_l/plik/plik_rd12_HM_v22b_TTTEEE.clik",
    "planck_2018_lowl.TT_clik": "low_l/commander/commander_dx12_v3_2_29.clik",
    "planck_2018_lowl.EE_clik": "low_l/simall/simall_100x143_offlike5_EE_Aplanck_B.clik",
}


def config(data):
    assert NAMES == FIXTURE["names"]
    base = data.resolve()/"baseline/plc_3.0"
    paths = {k: dict(clik_file=str(base/f)) for k, f in LIKES.items()}
    for key, f in LIKES.items():
        if not (base/f).exists():
            raise FileNotFoundError(paths[key]["clik_file"])
    extra = dict(non_linear="none", accurate_lensing=1, delta_l_max=1254,
                 l_max_g=12, l_max_pol_g=10, l_max_ur=17, l_max_ncdm=17,
                 T_cmb=2.7255, YHe=.2454006, Omega_k=0., k_pivot=.05,
                 N_ncdm=1, m_ncdm=.06, T_ncdm=.71611,
                 N_ur=3.046-(.71611/(4./11.)**(1./3.))**4,
                 recombination="HyRec", reio_parametrization="reio_camb",
                 reionization_width=.5, reionization_exponent=1.5,
                 helium_fullreio_redshift=3.5, helium_fullreio_width=.5,
                 radiation_streaming_approximation=2)
    params = {}
    for i, (key, (left, right)) in enumerate(zip(COSMO, LIMITS, strict=True)):
        params[key] = dict(prior=dict(min=left, max=right), proposal=FIXTURE["scale"][i],
                           ref=FIXTURE["center"][i])
    for key in ("ln1e10As", "omega_c"):
        params[key]["drop"] = True
    params["A_s"] = dict(value="lambda ln1e10As: 1.e-10*np.exp(ln1e10As)", derived=False)
    params["omega_cdm"] = dict(value="lambda omega_c: omega_c", derived=False)
    return dict(theory={"classy": {"extra_args": extra}}, likelihood=paths, params=params)


def check_model(model):
    assert set(model.parameterization.sampled_params()) == set(NAMES)
    assert set(model.likelihood) == set(LIKES)
    params = model.info()["params"]
    for key, setting in SPEC.items():
        if "prior" in setting:
            for subkey, value in setting["prior"].items():
                if params[key]["prior"][subkey] != value:
                    raise ValueError(f"Mismatched {key} prior")
        elif params[key]["value"] != setting.get("value", 0.):
            raise ValueError(f"Mismatched fixed nuisance parameter {key}")
    assert list(model.prior) == ["0", "SZ"]


def score_supplied(model, x, c):
    values = {k: v.get("value", 0.) for k, v in SPEC.items() if "prior" not in v}
    values.update(zip(NAMES, x, strict=True))
    cls = dict(zip(("tt", "ee", "bb", "te"), c, strict=True))
    return np.array([float(model.likelihood[name].log_likelihood(cls, **values))
                     for name in LIKES])


def probe(data, output, count, supplied=None):
    output.mkdir(parents=True, exist_ok=True)
    model = get_model(config(data))
    check_model(model)
    points = np.asarray([FIXTURE["seed_x"]] +
                        [x for m in FIXTURE["moves"] for x in m["positions"]]).reshape(10, 27)
    info = dict(threads=os.environ.get("OMP_NUM_THREADS"), names=NAMES,
                components=list(LIKES), stages=[], settings=config(data)["theory"])
    print("Starting independent evaluation", flush=True)
    for i, x in enumerate(points[:count]):
        start = time.perf_counter()
        post = model.logposterior(dict(zip(NAMES, x, strict=True)))
        elapsed = time.perf_counter()-start
        cl = model.provider.get_Cl(ell_factor=False, units="FIRASmuK2")
        cube = np.stack([cl[k][:2509] for k in ("tt", "ee", "bb", "te")])
        assert cube.shape == (4, 2509) and np.isfinite(cube).all()
        components = np.array([*post.loglikes, sum(post.logpriors)])
        np.testing.assert_allclose(score_supplied(model, x, cube), components[:3], atol=1.e-9, rtol=0)
        assert np.isfinite(components).all()
        row = dict(seconds=elapsed, parts=components.tolist())
        if supplied is not None:
            n = i//2-1
            file = "seed" if n < 0 else f"matched_{n//2}_{n%2}"
            with np.load(supplied/(file+".npz")) as f:
                np.testing.assert_allclose(x, f["x"][i%2], rtol=0., atol=1.e-12)
                raw = score_supplied(model, x, f["c"][i%2])
                delta = raw-f["parts"][i%2, :3]
                row.update(same_input_delta=delta.tolist(),
                           prior_offset=float(components[3]-f["parts"][i%2, 3]),
                           full_delta=(raw-components[:3]).tolist())
        np.savez(output/f"point_{i}.npz", x=x, c=cube, parts=components)
        print(i, row, flush=True)
        info["stages"].append(row)
        (output/"summary.json").write_text(json.dumps(info, allow_nan=False, indent=2)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--count", type=int, choices=range(1, 11), default=10)
    p.add_argument("--supplied", type=Path)
    opts = p.parse_args()
    probe(opts.data, opts.out, opts.count, opts.supplied)
