"""Compare all one-thread factorizations against the physical scalar field."""

import ctypes
import shutil
import subprocess

import numpy as np
import pytest

from research.planck.hmc.operator.device.source import HERE, hierarchy_source
from research.planck.hmc.operator.device.thread import ACTIVE, eliminate, generate, support


def test_fill_schedule():
    for region, active in ACTIVE.items():
        terms = support(region)
        order, slots = eliminate(active, terms)
        assert sorted(k for k, _, _ in order) == list(active)
        assert len(slots) < 6*len(active)
        for i, lower, upper in order:
            assert all((j, k) in slots for j in lower for k in upper)


@pytest.mark.skipif(not shutil.which("c++"), reason="Requires C++17")
@pytest.mark.parametrize("method", ["complete", "pcr", "sparse"])
def test_factored_system(tmp_path, method):
    prefix = """
#include <cmath>
using std::isfinite;
#define __device__
#define __forceinline__ inline
#define __noinline__
constexpr int N=103;
constexpr int KEEP=25;
"""
    code = (HERE/"thread.cu").read_text().split("__device__ __noinline__ void sample_background")[0]
    code = code[:code.index("__device__ __forceinline__ double time_of")]+code[
        code.index("template<int R>\n__device__ __forceinline__ int full_index"):]
    if method == "sparse":
        factors = "\n".join(generate(k) for k in ACTIVE)
    else:
        factors = (HERE/"thread_pcr.cu").read_text()
    code = code.replace("@SYSTEMS@", factors)
    feedback = (HERE/"lanes.cu").read_text()
    feedback = feedback[feedback.index("__device__ __forceinline__ int feedback_row"):]
    feedback = feedback[:feedback.index("__device__ __forceinline__ double sum_warp")]
    wrapper = """
template <int R>
bool solve(double* p,double k,int phase,double step,double* x,double* y) {
    constexpr int Q=dimension<R>();
    double m[System<R>::SIZE], state[N]={};
    if(!System<R>::factor(p,k,phase,step,m)) return false;
    evaluate_rows<R,false>(p,nullptr,k,phase,state,x,y);
    for(int j=0;j<Q;++j) y[j]=x[j]-step*y[j];
    System<R>::solve(m,y);
    return true;
}
extern "C" bool test(double* p,double k,int phase,double step,double* x,double* y) {
    if (phase<2) return solve<0>(p,k,phase,step,x,y);
    if (phase==2) return solve<2>(p,k,phase,step,x,y);
    return solve<3>(p,k,phase,step,x,y);
}
"""
    prefix += f"constexpr bool COMPLETE={int(method == 'complete')};\n"
    unit = prefix+hierarchy_source()+feedback+code+wrapper
    target = tmp_path/"solver.so"
    subprocess.run(["c++", "-std=c++17", "-O1", "-fPIC", "-shared", "-x", "c++", "-",
                    "-o", str(target)], input=unit, text=True, check=True)
    lib = ctypes.CDLL(str(target))
    arr = np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS")
    lib.test.argtypes = [arr, ctypes.c_double, ctypes.c_int, ctypes.c_double, arr, arr]
    lib.test.restype = ctypes.c_bool
    rng = np.random.default_rng(807)
    for phase, region in enumerate([0, 0, 2, 3]):
        n = 103 if method == "complete" else len(ACTIVE[region])
        for k in (.05, .3, 1., 3.):
            p = rng.uniform(.1, 1., 64)
            x = rng.normal(size=n)
            y = np.zeros_like(x)
            assert lib.test(p, k, phase, .006, x, y)
            np.testing.assert_allclose(x, y, rtol=1.e-10, atol=1.e-10)
