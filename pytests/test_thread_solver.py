"""Compare all one-thread factorizations against the physical scalar field."""

import ctypes
import shutil
import subprocess

import numpy as np
import pytest

from research.planck.hmc.operator.device.source import HERE, hierarchy_source
from research.planck.hmc.operator.device.thread import (
    ACTIVE, eliminate, field_precision, generate, precision_header, support,
)


def test_fill_schedule():
    for region, active in ACTIVE.items():
        terms = support(region)
        order, slots = eliminate(active, terms)
        assert sorted(k for k, _, _ in order) == list(active)
        assert len(slots) < 6*len(active)
        for i, lower, upper in order:
            assert all((j, k) in slots for j in lower for k in upper)


@pytest.mark.skipif(not shutil.which("c++"), reason="Requires C++17")
@pytest.mark.parametrize("method, precision", [
    ("complete", "fp64"), ("pcr", "fp64"), ("sparse", "fp64"), ("sparse", "fp32")
])
def test_factored_system(tmp_path, method, precision):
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
bool solve(double* p,double k,int phase,double step,double* x,double* y,double* a) {
    constexpr int Q=dimension<R>();
    double m[System<R>::SIZE], state[N]={};
    if(!System<R>::factor(p,k,phase,step,m)) return false;
    evaluate_rows<R,false>(p,nullptr,k,phase,state,x,y);
    for(int j=0;j<Q;++j) y[j]=x[j]-step*y[j];
    System<R>::solve(m,y);
    // Assemble M from field evaluations on basis vectors, independently of
    // the symbolic nonzero pattern and the elimination order.
    double e[Q]={};
    for(int c=0;c<Q;++c) {
        e[c]=1;
        evaluate_rows<R,false>(p,nullptr,k,phase,state,e,a+c*Q);
        for(int j=0;j<Q;++j) a[c*Q+j]=e[j]-step*a[c*Q+j];
        e[c]=0;
    }
    return true;
}
extern "C" bool test(double* p,double k,int phase,double step,double* x,double* y,double* a) {
    if (phase<2) return solve<0>(p,k,phase,step,x,y,a);
    if (phase==2) return solve<2>(p,k,phase,step,x,y,a);
    return solve<3>(p,k,phase,step,x,y,a);
}
"""
    prefix += f"constexpr bool COMPLETE={int(method == 'complete')};\n"
    single = precision != "fp64"
    wrapper = wrapper.replace("double", "Scalar")
    unit = (prefix+precision_header(precision)+field_precision(hierarchy_source(), single)
            +feedback+code+wrapper)
    target = tmp_path/"solver.so"
    subprocess.run(["c++", "-std=c++17", "-O1", "-fPIC", "-shared", "-x", "c++", "-",
                    "-o", str(target)], input=unit, text=True, check=True)
    lib = ctypes.CDLL(str(target))
    dtype = np.float32 if single else np.float64
    scalar = ctypes.c_float if single else ctypes.c_double
    arr = np.ctypeslib.ndpointer(dtype=dtype, ndim=1, flags="C_CONTIGUOUS")
    lib.test.argtypes = [arr, scalar, ctypes.c_int, scalar, arr, arr, arr]
    lib.test.restype = ctypes.c_bool
    rng = np.random.default_rng(807)
    for phase, region in enumerate([0, 0, 2, 3]):
        n = 103 if method == "complete" else len(ACTIVE[region])
        for k in (.05, .3, 1., 3.):
            p = rng.uniform(.1, 1., 64).astype(dtype)
            x = rng.normal(size=n).astype(dtype)
            y = np.zeros_like(x)
            a = np.empty(n*n, dtype=dtype)
            assert lib.test(p, k, phase, .006, x, y, a)
            # The small-k RSA test includes k^-4 in the first row.
            # Check the backward error and distinguish poorly conditioned cases.
            matrix = a.reshape(n, n).T.astype(np.float64)
            residual = np.linalg.norm(matrix @ (x.astype(float)-y))
            scale = np.linalg.norm(matrix, np.inf)*np.linalg.norm(x)
            assert residual/scale < 12*np.finfo(dtype).eps
            cond = np.linalg.cond(matrix, np.inf)
            tol = 1.e-10
            if single:
                tol = min(2.e-4, 12*np.finfo(dtype).eps*max(4., cond))
            np.testing.assert_allclose(x, y, rtol=tol, atol=tol)
