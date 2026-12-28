"""Check compact readout independently of the integrator and of the Planck data."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from abcmb import model_specs, species
from abcmb.perturbations import PerturbationEvolver
from abcmb.utils import constants
from abcmb.utils.moment_history import moment_layout


class Background:
    """Smooth test functions with a streaming transition inside the time grid."""

    def tau(self, lna):
        return 14000 * jnp.exp(0.5 * lna)

    def tau_c(self, lna, params):
        return 1e6 * jnp.exp(2 * lna)

    def aH(self, lna, params):
        return 2 / self.tau(lna)

    def Tm(self, lna, params):
        return params["TCMB0"] * jnp.exp(-lna)

    TCMB = Tm

    def xe(self, lna):
        return 0.5 * jnp.ones_like(lna)


@pytest.mark.parametrize("rsa,massive,efa,width", [(True, True, 31., 25), (False, True, None, 22),
                                                   (True, False, None, 13)])
def test_history_and_tangent(rsa, massive, efa, width):
    settings = dict(rsa=rsa, compact_history=True)
    settings["3efa_ktau_trigger"] = efa
    if not rsa:
        settings.update(l_max_g=9, l_max_pol_g=6, l_max_massive_nu=12)
    specs = model_specs.load_specs(settings)
    fluids, names = model_specs.populate_species((species.MassiveNeutrino,) if massive else (), specs)
    pe = PerturbationEvolver(fluids, names, specs=specs)
    size = 1 + sum(s.num_equations for s in fluids)
    columns, reader = pe._table_layout()
    assert len(columns) == width
    assert 1 + sum(s.num_equations for s in pe.species_list) == size
    params = dict(TCMB0=constants.TCMB_today, omega_b=0.02237, omega_cdm=0.12, YHe=0.245,
                  T_nu_massive=0.71611, T_nu_massless=0.71611, N_nu_massless=2.046,
                  N_nu_massive=1., m_nu_massive=0.06)
    args = (Background(), params)
    times = jnp.linspace(-7., 0., 5)
    k = jnp.array([0.01, 0.1])
    rng = np.random.default_rng(13)
    y, dy = jnp.asarray(rng.normal(size=(2, size, times.size, k.size)))

    def compare(modes):
        full = pe.make_output_table(times, modes, args, k=k)
        compact = reader.make_output_table(times, modes[jnp.asarray(columns)], args, k=k)
        return full, compact

    for full, compact in jax.jit(lambda x, dx: jax.jvp(compare, (x,), (dx,)))(y, dy):
        assert jax.tree.structure(full) == jax.tree.structure(compact)
        for a, b in zip(jax.tree.leaves(full), jax.tree.leaves(compact), strict=True):
            assert np.isfinite(a).all()
            np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12)


def test_default_and_guard():
    specs = model_specs.load_specs({})
    fluids, names = model_specs.populate_species((), specs)
    pe = PerturbationEvolver(fluids, names, specs=specs)
    assert pe._table_layout()[0] is None

    class CustomPhoton(species.Photon):
        pass

    with pytest.raises(ValueError, match="standard scalar"):
        moment_layout((CustomPhoton(1, specs),), specs)


@pytest.mark.parametrize("precision,schur", [("fp16", True), ("mixed", False)])
def test_precision_guard(precision, schur):
    specs = model_specs.load_specs(dict(linear_precision=precision, hierarchy_schur=schur))
    fluids, names = model_specs.populate_species((), specs)
    with pytest.raises(ValueError, match="precision"):
        PerturbationEvolver(fluids, names, specs=specs)
