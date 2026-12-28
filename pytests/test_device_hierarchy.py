"""Check the actual CUDA row functions on CPU, including all scalar regimes."""

import ctypes
import shutil
import subprocess
import tempfile
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from abcmb import species
from abcmb.perturbations import PerturbationEvolver
from research.planck.hmc.operator.device.coefficients import Grid, background_fields
from research.planck.hmc.operator.device.check_matrix import library
from research.planck.hmc.operator.device.source import EXPECTED, hierarchy_source, validate


class Background:
    def aH(self, t, params):
        return 0.02*jnp.exp(-0.5*(t+5.))

    def tau(self, t):
        return 100.*jnp.exp(0.5*(t+5.))

    def xe(self, t):
        return 0.65+jnp.exp(t)

    def tau_c(self, t, params):
        return 20.*jnp.exp(2.*(t+5.))/self.xe(t)

    def TCMB(self, t, params):
        return params["TCMB0"]*jnp.exp(-t)

    def Tm(self, t, params):
        return 0.99999*self.TCMB(t, params)


def hierarchy():
    specs = dict(l_max_g=12, l_max_pol_g=10, l_max_massive_nu=17, l_max_massless_nu=17,
                 ufa_ktau_trigger=30, rsa=True)
    specs["3efa_ktau_trigger"] = 31.
    fluids = tuple(getattr(species, name)(first, specs) for name, first, _ in EXPECTED)
    return PerturbationEvolver(fluids, {f.name: i for i, f in enumerate(fluids)}, specs=specs)


def test_specialization_guards():
    pe = hierarchy()
    validate(pe)
    pe.specs["l_max_g"] += 1
    with pytest.raises(ValueError, match="l_max_g"):
        validate(pe)
    with pytest.raises(ValueError):
        Grid(0)


@pytest.mark.skipif(not shutil.which("c++"), reason="Requires a C++ compiler")
def test_device_rows_against_physical_equations():
    pe, bg, host = hierarchy(), Background(), library()
    params = dict(omega_b=0.0223, omega_cdm=0.120, YHe=0.245, TCMB0=2.35e-4,
                  N_nu_massless=2.046, T_nu_massless=0.714, T_nu_massive=0.716,
                  N_nu_massive=1., m_nu_massive=0.06)
    t = jnp.asarray(-5.)
    values = np.asarray(background_fields(pe, t, bg, params))
    for k, rsa in ((0.04, False), (0.305, False), (0.71, False), (3., True)):
        def physical(y):
            return pe.get_derivatives(t, y, (k, bg, params, -6. if rsa else -4.))

        expected = jax.jacfwd(physical)(jnp.zeros(103))
        actual = np.empty((103, 103))
        host.build(actual, values, k, int(rsa))
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.skipif(not shutil.which("c++"), reason="Requires a C++ compiler")
def test_moving_grid_derivative_and_radiation_chain_rule():
    # Use random fields to separate the product terms in the RSA substitution.
    wrapper = r"""
    extern "C" void rows(double* out, double* derivative, const double* knots, double f) {
        double p[64], dp[64];
        for (int j=0; j<64; ++j) {
            p[j] = interpolate(knots,j,f);
            dp[j] = slope(knots,j,f);
        }
        for (int i=0; i<103; ++i) {
            auto a = hierarchy(p,1.3,i,true,true,true,false);
            auto d = hierarchy(dp,1.3,i,true,true,true,true);
            substitute_radiation(a,p,1.3*1.3,i);
            radiation_tangent(d,p,dp,a.vh,1.3*1.3,i);
            out[i] = a.veta;
            out[103+i] = a.vdrag;
            derivative[i] = d.veta;
            derivative[103+i] = d.vdrag;
        }
    }
    """
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder)/"rows.so"
        code = "#define __device__\n#define __forceinline__ inline\n" + hierarchy_source() + wrapper
        subprocess.run(["c++", "-std=c++17", "-O2", "-shared", "-fPIC", "-x", "c++",
                        "-", "-o", path], check=True, text=True, input=code)
        lib = ctypes.CDLL(str(path))
    buf = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    lib.rows.argtypes = [buf, buf, buf, ctypes.c_double]
    lib.rows.restype = None
    knots = np.random.default_rng(33).normal(size=(6, 64))

    def apply(f):
        values = np.empty((2, 206))
        lib.rows(*values, knots, f)
        return values

    for f in [0., 0.17, 0.67, 1.]:
        h = 1e-5
        fd = (apply(f+h)[0]-apply(f-h)[0])/(2*h)
        np.testing.assert_allclose(fd, apply(f)[1], rtol=1e-8, atol=1e-8)


@pytest.mark.skipif(not shutil.which("c++"), reason="Requires a C++ compiler")
def test_warp_layout_and_feedback(tmp_path):
    from research.planck.hmc.operator.device import source

    # Compile the same lane expressions used by NVRTC with a host thread index.
    lane_source = (source.HERE/"lanes.cu").read_text().split(
        "__device__ __forceinline__ double sum_warp")[0]
    code = """
#define __device__
#define __forceinline__ inline
struct { int x; } threadIdx;
""" + hierarchy_source() + lane_source + """
extern "C" void layout(int* permutation, int* feedback) {
    for (int t=0; t<128; ++t) {
        threadIdx.x = t;
        permutation[t] = physical_row();
    }
    for (int t=0; t<19; ++t) feedback[t] = feedback_row(t);
}
"""
    path = tmp_path/"layout.so"
    subprocess.run(["c++", "-std=c++17", "-O2", "-shared", "-fPIC", "-x", "c++",
                    "-", "-o", path], check=True, text=True, input=code)
    lib = ctypes.CDLL(str(path))
    buf = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    lib.layout.argtypes = [buf, buf]
    lib.layout.restype = None
    permutation, feedback = np.empty(128, np.int32), np.empty(19, np.int32)
    lib.layout(permutation, feedback)
    np.testing.assert_array_equal(np.sort(permutation), np.arange(128))
    slots = np.argsort(permutation)
    for first, stop in ((2, 4), (4, 17), (17, 28), (28, 46),
                        (46, 64), (64, 82), (82, 100), (100, 103)):
        where = slots[first:stop]
        assert where[0]//32 == where[-1]//32
        assert np.all(np.diff(where) == 1)
    np.testing.assert_array_equal(feedback,
                                  [0, 1, 2, 3, 4, 5, 6, 17, 19, 28, 29,
                                   46, 47, 64, 65, 82, 83, 100, 101])
