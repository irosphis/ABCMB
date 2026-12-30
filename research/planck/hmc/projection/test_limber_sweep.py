"""CPU replay of the device body against JAX, including moving query derivatives."""

import ctypes
import shutil
import subprocess

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from . import lens_map, limber_sweep


def host_launch(tmp, rows):
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ is required for the host replay")
    header = """
#include <cmath>
#include <algorithm>
#define __device__
#define __forceinline__ inline
#define HOST_CHECK
using namespace std;
"""
    driver = """
extern "C" void host(
    const double* x, const double* ell, const double* nodes, const double* fields,
    const double* spline, const double* high, double* result,
    int batch, int nt, int nx, int nh, int nl) {
    const int blocks=(nt+SPAN-1)/SPAN;
    for (int b=0;b<batch;++b) {
        const int offset=b*ROWS*nt;
        for (int g=0;g<blocks;++g)
            for (int i=0;i<nl;++i)
                integrate(x,ell,nodes+b*2*(nh+1),fields+3*offset,spline+2*offset*nx,
                          high+offset*nh,result+(b*blocks+g)*(ROWS+1)*nl,
                          g*SPAN,min(nt,(g+1)*SPAN),nt,nx,nh,nl,i);
    }
}
"""
    lib = tmp / f"limber-{rows}.so"
    subprocess.run(
        [compiler, "-std=c++17", "-O2", "-fPIC", "-shared", "-x", "c++", "-", "-o", str(lib)],
        text=True,
        input=header + limber_sweep.source(rows) + driver,
        check=True,
    )
    fn = ctypes.CDLL(str(lib)).host
    fn.argtypes = [np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")] * 7 + [
        ctypes.c_int
    ] * 5
    fn.restype = None

    def execute(*args):
        shape = limber_sweep.output_shape(rows, *args)
        batch, _, nt, _ = args[3].shape
        out = np.full(shape.shape, np.nan)
        fn(
            *(np.ascontiguousarray(x) for x in args),
            out,
            batch,
            nt,
            len(args[0]),
            args[5].shape[-1],
            len(args[1]),
        )
        return out

    def launch(*args):
        shape = limber_sweep.output_shape(rows, *args)
        return jax.pure_callback(execute, shape, *args, vmap_method="sequential")

    return launch


@pytest.mark.parametrize("rows", [1, 2, 5])
def test_moving_queries(rows, tmp_path):
    # Include both extrapolation regions, exact knots, reversed intervals,
    # zero weights and an incomplete final time block.
    rng = np.random.default_rng(403)
    nt, nx, nh = 39, 31, 5
    k = jnp.asarray([0.25, 2.0, 3.0, 5.0, 6.0, 12.0])
    knots = jnp.stack((k, jnp.log(k)), axis=1)
    ell = jnp.asarray([1.0, 2.0, 3.0, 5.17, 9.0, 17.0, 70.0, 121.0])
    multipoles = jnp.stack((ell, jnp.log(ell)), axis=1)
    x = jnp.linspace(jnp.log(k[0]), jnp.log(k[1]), nx)
    chi = jnp.asarray(rng.uniform(0.25, 8.0, nt)).at[:3].set(jnp.array([1.0, 2.0, 4.0]))
    w = jnp.asarray(rng.normal(size=nt)).at[-1].set(0.0)
    spline = jnp.asarray(rng.normal(size=(nt, nx, 2)))
    logd = jnp.asarray(rng.normal(size=(nt, nh)))
    args = chi, w, spline, logd

    def fields(dist, weight, table, high):
        return jnp.stack((dist, jnp.log(dist), weight), axis=-1), table, high

    def reference(dist, weight, table, high):
        def sample(d, v, a, b):
            q = jnp.log(ell) - jnp.log(d)
            z = ell / d
            inside = lens_map.hermite(x, a[:, 0], a[:, 1], jnp.clip(q, knots[0, 1], knots[1, 1]))
            inside *= (jnp.clip(z, k[0], k[1]) / z) ** 2
            tail = jnp.exp(jnp.interp(q, knots[1:, 1], b) - 2 * q)
            return v * jnp.where(z <= k[1], inside, tail) ** 2

        t = jax.vmap(sample)(dist, weight, table, high)
        return jnp.sum(t, axis=0), jnp.sum(t * jnp.log(dist)[:, None], axis=0)

    packed = [fields(*args)]
    pp, moment = reference(*args)
    values = [pp]
    for _ in range(rows - 1):
        tangents = jax.tree.map(lambda x: jnp.asarray(rng.normal(size=x.shape)), args)
        packed.append(jax.jvp(fields, args, tangents)[1])
        values.append(jax.jvp(reference, args, tangents)[1][0])
    values.append(moment)
    inputs = jax.tree.map(lambda *x: jnp.stack(x)[None], *packed)
    launch = host_launch(tmp_path, rows)
    out = jax.jit(launch)(x, multipoles, knots[None], *inputs)
    np.testing.assert_allclose(out.sum(1)[0], jnp.stack(values), rtol=5e-12, atol=5e-12)


def test_reject_invalid_columns():
    for n in (0, True, 3, 4, 6):
        with pytest.raises(ValueError):
            limber_sweep.source(n)
