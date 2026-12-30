"""Guard CPU thermal placement and avoid the unused fixed-iteration structure probe."""

from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

import boltzmann
from .initialization import arrays_hash, check


def test_explicit_external_model(monkeypatch):
    probes = []

    class Stub:
        def __init__(self, **kwargs):
            self.PE = SimpleNamespace(
                specs={"k_grid": kwargs["k_grid"], "linear_precision": kwargs["linear_precision"]},
                jac_structure=None,
            )
            self.SS = SimpleNamespace(
                spectrum_only_params=("A_s", "n_s"),
                ksets=(1,),
                k_node_matrix=np.ones((2, 1)),
                n_k_cmb=1,
            )
            self.specs = {"bbn_type": ""}

        def prepare_jit(self, examples):
            probes.append(len(examples))
            self.PE.jac_structure = (1,)
            return self

        def add_derived_parameters(self, p):
            return p

        def get_BG_batched(self, p, dp=None, **kwargs):
            assert kwargs["map_recombination"]
            if self.PE.jac_structure is not None:
                assert set(kwargs) == {"map_recombination"}
            else:
                assert kwargs["shardfn"](p) is p
                assert kwargs["dir_shardfn"](dp) is dp
            return p, dp

    monkeypatch.setattr(boltzmann, "Model", Stub)
    monkeypatch.setattr(boltzmann, "physical", lambda x: {"a": x[0], "b": x[3]})
    monkeypatch.setattr(
        boltzmann,
        "stack_batch",
        lambda p, shard: ({k: jnp.stack([v[k] for v in p]) for k in p[0]},),
    )
    x = jnp.arange(12, dtype=jnp.float64).reshape(2, 6)
    a = boltzmann.prepare(x, grid="sparse")
    b = boltzmann.prepare(x, grid="sparse", external_ode=True)
    assert probes == [2]
    native = boltzmann.stages(a, map_recombination=True)[1][0]
    _, (host, evolve, _) = boltzmann.stages(b, map_recombination=True, external_ode=True)
    for dual in (False, True):
        assert arrays_hash(native(x, dual)) == arrays_hash(host(x, dual))
    with pytest.raises(ValueError, match="Native Kvaerno5"):
        evolve((), None)
    for m, mapped in ((a, True), (b, False)):
        with pytest.raises(ValueError, match="external producer"):
            boltzmann.stages(m, map_recombination=mapped, external_ode=True)
    b.specs["bbn_type"] = "linx"
    with pytest.raises(ValueError, match="fixed-helium"):
        boltzmann.stages(b, map_recombination=True, external_ode=True)


def test_manifest():
    pair = {"host_sha256": "a", "ode_sha256": "b", "channels": ["c"]}
    control = {
        "external_ode": False,
        "dual": True,
        "waves": "k",
        "positions": "p",
        "pairs": [pair] * 8,
    }
    other = {**control, "external_ode": True}
    check(control, other)
    for k, v in [("dual", False), ("positions", "q"), ("external_ode", False), ("pairs", [])]:
        with pytest.raises(ValueError):
            check(control, {**other, k: v})
    for field in pair:
        with pytest.raises(ArithmeticError):
            check(control, {**other, "pairs": [pair] * 7 + [{**pair, field: None}]})
