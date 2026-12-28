"""Run upstream ABCMB's unmodified evolution_one_k on the common physical state.

Load the two pinned solver files in a private package, leaving all other
imports in the ABCMB process alone. Both solvers receive the same ABCMB
species, thermodynamic history, modes and requested output times.
"""

import hashlib
import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import jax
import jax.numpy as jnp

from .hierarchy import KEEP
from .measure import measured

UPSTREAM = "8e9ce1faacdfb49ebbf21ad42496f6d90547746b"
SHA = {
    "perturbations": "9f83c72f25101bb77a9953296bb75ec8bfcaf082835ab0d5d03f93113e183387",
    "fixediter_kvaerno5": "9d23bbf3830f5cc9084e2365ae4e46512151a3085fdaea0688265c11fcbe9243",
}


def _load(name, path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA[path.stem]:
        raise ValueError(f"Expected {path.name} from ABCMB {UPSTREAM}")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def native_evolver(root, pe, method="fixediter_kvaerno5"):

    if method not in ("fixediter_kvaerno5", "kvaerno5"):
        raise ValueError(method)
    base = Path(root) / "abcmb"
    pkg = "_abcmb_control_" + UPSTREAM
    if pkg + ".perturbations" not in sys.modules:
        for name in (pkg, pkg + ".utils"):
            obj = ModuleType(name)
            obj.__path__ = []
            sys.modules[name] = obj
        from abcmb.utils import batching, constants, deprecation, quadrature, tables

        for obj in (constants, quadrature, tables, batching, deprecation):
            tag = obj.__name__.split(".")[-1]
            sys.modules[pkg + ".utils." + tag] = obj
            setattr(sys.modules[pkg + ".utils"], tag, obj)
        _load(pkg + ".utils.fixediter_kvaerno5", base / "utils/fixediter_kvaerno5.py")
        _load(pkg + ".perturbations", base / "perturbations.py")
    cls = sys.modules[pkg + ".perturbations"].PerturbationEvolver
    return cls(
        pe.species_list,
        pe.species_dict,
        k_axis_perturbations=pe.k_axis_perturbations,
        specs={**pe.specs, "PE_solver": method},
    )


def prepare_native(root, pe, method, z, report):
    """Finish static setup on a real background batch, before tracing either driver."""
    original = native_evolver(root, pe, method)
    if method == "fixediter_kvaerno5":
        original, report["probe_s"] = measured(original.probe_structure, z, True)
    return original


def native_stage(pe, chunk=100):
    """Map the original solve over the same k grid and select the saved columns."""
    from abcmb.utils.batching import jvp_stage

    def per_cosmology(bg, params):
        grid = pe.lna_grid(bg, params)

        def one(k):
            state = pe.evolution_one_k(k, grid, (bg, params))
            return state[:, jnp.array(KEEP)]

        k = pe.k_axis_perturbations
        if chunk is None or len(k) <= chunk:
            return jax.vmap(one)(k)
        if len(k) % chunk:
            raise ValueError("Use a chunk that divides this wave grid")
        hs = jax.lax.map(jax.vmap(one), k.reshape(-1, chunk))
        return hs.reshape(len(k), len(grid), len(KEEP))

    @jax.jit
    def calculate(z, dz):
        val, d = jvp_stage(jax.vmap(per_cosmology), z, dz)
        return val[None] if dz is None else jnp.concatenate((val[None], d))

    return calculate
