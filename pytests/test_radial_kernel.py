"""Exercise the native radial formulas on a host without a CUDA device."""

from pathlib import Path
import shutil
import ctypes
import subprocess

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from abcmb.utils import bessel


@pytest.mark.skipif(not shutil.which("c++"), reason="Requires a C++ compiler")
def test_fused_radial_and_tangent(tmp_path):
    wrapper = """
extern "C" void sample(const double* x, const double* spec, const double* tab,
                       int n, int count, double* y) {
    for (int i=0; i<count; ++i) {
        Radial r = values(x[i], spec, tab, n);
        Radial d = derivative(r, x[i], spec);
        double row[] = {r.t0,r.t1,r.t2,r.e,d.t0,d.t1,d.t2,d.e};
        for (int q=0; q<8; ++q) y[8*i+q] = row[q];
    }
}
"""
    path = (Path(__file__).parents[1]/"research/planck/hmc/projection/radial.cu")
    unit = "#include <cmath>\n#define __device__\n#define __forceinline__ inline\n#define HOST_CHECK\n"
    out = tmp_path/"test_radial.so"
    subprocess.run(["c++", "-std=c++17", "-shared", "-O3", "-fPIC", "-x", "c++",
                    "-", "-o", str(out)], input=unit+path.read_text()+wrapper, text=True, check=True)
    handle = ctypes.CDLL(str(out))
    arr = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    handle.sample.argtypes = [arr, arr, arr, ctypes.c_int, ctypes.c_int, arr]
    handle.sample.restype = None

    def reference(idx, x):
        ell, phi = bessel.phi_all(idx)
        def call(u):
            a, b, c = phi(u)
            norm = jnp.sqrt(3./8.*(ell+2)*(ell+1)*ell*(ell-1))
            return jnp.stack((a, b, c, norm*a/u**2), -1)
        return jnp.concatenate(jax.jvp(call, (x,), (jnp.ones_like(x),)), -1)

    ell = np.asarray(bessel.bessel_l_tab, dtype=np.float64)
    spec = np.stack([ell, np.sqrt(3./8.*(ell+2)*(ell+1)*ell*(ell-1)),
                     *(np.asarray(getattr(bessel, f"xphi{i}_tab"))[j]
                       for i in range(3) for j in (0, -1))], axis=-1)
    table = np.stack([np.asarray(getattr(bessel, f"phi{i}_tab")).T for i in range(3)], 1)
    grid = np.random.default_rng(495).uniform(.1, 8000., (len(ell), 130))
    edge = spec[:, 2:]
    xs = np.ascontiguousarray(np.concatenate((grid, edge, np.nextafter(edge, 0.),
                                               np.nextafter(edge, np.inf),
                                               (spec[:, 2::2]+spec[:, 3::2])/2.), axis=1))
    xs = np.maximum(xs, 1.e-5)
    y = np.empty((*xs.shape, 8))
    for i in range(len(ell)):
        handle.sample(xs[i], spec[i], np.ascontiguousarray(table[i]), table.shape[-1],
                      xs.shape[1], y[i])
    target = jax.jit(jax.vmap(reference))(jnp.arange(len(ell)), jnp.asarray(xs))
    assert np.isfinite(y).all()
    np.testing.assert_allclose(y, target, rtol=5.e-9, atol=1.e-12)
