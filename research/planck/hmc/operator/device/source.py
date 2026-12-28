"""Generate the same specialization for a host matrix check and NVRTC."""

import json
from pathlib import Path

import numpy as np

from .coefficients import FIELDS

HERE = Path(__file__).resolve().parent
EXPECTED = (
    ("DarkEnergy", 1, 0), ("ColdDarkMatter", 1, 1), ("Baryon", 2, 2),
    ("Photon", 4, 24), ("MasslessNeutrino", 28, 18), ("MassiveNeutrino", 46, 57),
)


def validate(pe):
    """Refuse configurations for which the row derivation is not applicable."""
    from abcmb import species

    rows = tuple((s.name, s.first_idx, s.num_equations) for s in pe.species_list)
    if rows != EXPECTED or any(type(s) is not getattr(species, s.name) for s in pe.species_list):
        raise ValueError("Only the unmodified scalar LCDM species are supported")
    expected = dict(l_max_g=12, l_max_pol_g=10, l_max_massive_nu=17,
                    l_max_massless_nu=17, ufa_ktau_trigger=30, rsa=True)
    expected["3efa_ktau_trigger"] = 31
    for key, value in expected.items():
        if pe.specs.get(key) != value:
            raise ValueError(f"Unsupported {key} for this specialization")


def number(value):
    return format(float(value), ".17g")


def hierarchy_source():
    from abcmb.species import MassiveNeutrino

    source = (HERE / "hierarchy.cu").read_text()
    indices, offset = [], 0
    for name in FIELDS:
        indices.append(f"{name}={offset}")
        offset += 3 if name.startswith("C") else 1
    source = source.replace("@FIELDS@", ", ".join(indices))
    for i, value in enumerate(np.asarray(MassiveNeutrino.dlfdlq_3p)):
        source = source.replace(f"@DF{i}@", number(value))
    return source


def kernel_source(pe, grid, directions=0, *, fixed=False, warp=False,
                  align_events=False, descending=False, method="kvaerno5", register_factors=False,
                  pcr_precision="fp64", phase_limit=False, refinement=0):
    import diffrax
    from ..trajectory_cuda import COMMON, tableau
    validate(pe)
    if directions not in (0, 1, 2, 3, 4):
        raise ValueError("Expected 0 to 4 incoming physical directions")
    if method not in ("kvaerno5", "rodas5p"):
        raise ValueError("Expected kvaerno5 or rodas5p")
    if method == "rodas5p" and (not warp or fixed):
        raise ValueError("Rodas5P requires adaptive steps with the warp-local solver")
    if align_events and (fixed or pe.specs.get("rsa_ktau_trigger", 0.) < 31.):
        raise ValueError("Aligned events require adaptive steps and ordered switching times")
    if type(refinement) is not int or refinement not in (0, 1, 2):
        raise ValueError("Expected a refinement level of 0, 1 or 2")
    if refinement and (fixed or phase_limit):
        raise ValueError("Refinement requires the ordinary adaptive step ceiling")
    if phase_limit and not (align_events and method == "rodas5p"):
        raise ValueError("The early phase limiter requires aligned Rodas5P")
    if pcr_precision not in ("fp64", "mixed", "fp32"):
        raise ValueError("Unknown tridiagonal precision")
    register_factors = register_factors or pcr_precision != "fp64"
    if register_factors and not warp:
        raise ValueError("Register factors require the warp solver")
    tab = diffrax.Kvaerno5.tableau
    conventional = dict(pcoeff_PE=.25, icoeff_PE=.8, dcoeff_PE=0., dtmax_PE=.03)
    if any(pe.specs[key] != value for key, value in conventional.items()):
        raise ValueError("Only the standard scalar PID controller is supported")
    cols, _ = pe._table_layout()
    if cols is None or fixed:
        cols = tuple(range(103))
    slots = np.full(103, -1, dtype=int)
    slots[list(cols)] = np.arange(len(cols))
    cfg = dict(RATE=grid.rate, NC=directions+1, FIXED=int(fixed), WARP=int(warp), KEEP=len(cols),
               ALIGN_EVENTS=int(align_events), DESCENDING=int(descending),
               MAX_STEPS=pe.specs["max_steps_PE"] * (1 << refinement))
    header = "\n".join(f"constexpr int {name} = {value};" for name, value in cfg.items())
    floats = {"GAMMA": tab.a_diagonal[1], "LIMBER": pe.specs["k_limber_start"],
              "SPLIT": pe.specs["k_split_PE"], "STEP_CEILING": 0.03 / (1 << refinement)}
    for i, tier in enumerate(("small", "large", "limber")):
        for err in ("atol", "rtol"):
            floats[err.upper()+str(i)] = pe.specs[f"{err}_{tier}_k_PE"] * (1., .2, .04)[refinement]
    if np.isposinf(floats["LIMBER"]):
        floats["LIMBER"] = np.finfo(float).max
    ros = method == "rodas5p"
    header += f"\n#define RODAS {int(ros)}"
    header += f"\n#define REGISTER_FACTORS {int(register_factors)}"
    header += f"\n#define PHASE_LIMIT {int(phase_limit)}"
    factor = "double" if pcr_precision == "fp64" else "float"
    rhs = "float" if pcr_precision == "fp32" else "double"
    header += f"\nusing PcrFactor = {factor};\nusing PcrRhs = {rhs};"
    if ros:
        data = json.loads((HERE / "rodas5p.json").read_text())
        floats["GAMMA"] = data["gamma"]
        for var, key in (("TIME", "nodes"), ("A", "A"), ("D", "d"), ("C", "C"), ("DENSE", "dense")):
            a = np.ravel(data[key])
            header += f"\n__constant__ double R_{var}[{a.size}] = {{" + ", ".join(map(number, a)) + "};"
    header += "\n" + "\n".join(f"constexpr double {key} = {number(value)};"
                               for key, value in floats.items())
    header += "\n__constant__ double C_STAGE[6] = {" + ", ".join(map(number, tab.c)) + "};"
    header += "\n__constant__ int SLOT[103] = {" + ", ".join(map(str, slots)) + "};\n"
    evolution = (HERE / "evolve.cu").read_text().replace(
        "@EVENTS@", (HERE / "events.cu").read_text())
    for key in ("mixed", "rodas"):
        text = (HERE / (key+".cu")).read_text() if ros else ""
        evolution = evolution.replace("@"+key.upper()+"@", text)
    return "\n".join((header, tableau(COMMON, tab), hierarchy_source(),
                      (HERE.parent / "factor.cu").read_text(), (HERE / "lanes.cu").read_text(),
                      evolution))
