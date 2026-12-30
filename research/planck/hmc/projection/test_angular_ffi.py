"""Replay the CUDA body as C++ and test its derivative rule on CPU."""

import ctypes
import shutil
import subprocess

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from . import angular
from . import angular_blocks as ab
from . import angular_ffi as op
from .test_angular_blocks import geometry


def compile_body(tmp):
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("C++ compiler missing")
    src = (
        """
#include <cmath>
#define __device__
#define __forceinline__ inline
#define HOST_CHECK 1
using namespace std;
"""
        + op.source()
        + """
extern "C" void replay(const double* d, const double* m, const double* p,
  const double* a, double* out, int tiles,int nl,int width) {
  for (int t=0;t<tiles;t++) {
    const int count=(nl+SPAN-1)/SPAN;
    for (int i=0;i<count;i++)
      for(int lane=0;lane<width;lane++)
        piece(d+t*12*nl*width,m,p,a+t*14*width,out+(t*count+i)*4*width,
              SPAN*i,min(nl,SPAN*(i+1)),nl,width,lane);
  }
}
"""
    )
    path = tmp / "sum.so"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-x",
            "c++",
            "-",
            "-O3",
            "-fPIC",
            "-shared",
            "-ffp-contract=off",
            "-o",
            str(path),
        ],
        input=src,
        text=True,
        check=True,
    )
    fn = ctypes.CDLL(str(path)).replay
    fn.restype = None
    fn.argtypes = [np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")] * 5 + [
        ctypes.c_int
    ] * 3
    return fn


def test_pieces(tmp_path):
    call = compile_body(tmp_path)
    rng = np.random.default_rng(45)
    for nl, width in [(3, 2), (24, 32), (73, 64), (3761, 8)]:

        def host(x):
            return np.ascontiguousarray(x, dtype=np.float64)

        table = rng.normal(size=(2, 12, nl, width))
        powers = rng.normal(size=(3, nl))
        mu = rng.random((2, width)) * 1e-6
        shear = rng.normal(size=(2, width)) * 1e-8
        ell = jnp.arange(2, nl + 2, dtype=jnp.float64)
        mult = host(ab.multipoles(ell))
        coeff = host(ab.factors(jnp.asarray(mu), jnp.asarray(shear)))
        partial = np.full((2, (nl + op.SPAN - 1) // op.SPAN, 4, width), np.nan)
        call(table, mult, powers, coeff, partial, 2, nl, width)
        reference = []
        for d, s, g in zip(table, mu, shear, strict=True):
            base = angular._correlations(
                tuple(jnp.asarray(powers[:, :, None])),
                jnp.asarray(s),
                jnp.asarray(g),
                (jnp.asarray(d), ell[:, None] * (ell[:, None] + 1)),
                correction=False,
            )
            reference.append(np.stack(base))
        np.testing.assert_allclose(partial.sum(1), np.stack(reference), rtol=3e-12, atol=2e-12)


def test_external_response():
    geom = geometry(40, 33)

    def fake(table, mult, powers, angles):
        def one(pair):
            d, coefs = pair
            atten, basis = ab.kernels(d, mult, coefs)
            return jnp.stack(
                [
                    jnp.sum(powers[i, :, None] * atten * b, axis=0)
                    for i, b in zip((0, 2, 2, 1), basis, strict=True)
                ]
            )

        return jax.lax.map(one, (table, angles))[:, None]

    kernel = op.differentiated(fake)

    def run(v, device):
        args = geom, v[:3], v[3] * 1.0e-12, 34
        if device:
            return jnp.stack(ab.correlate(*args, separate=True, kernel=kernel))
        return jnp.stack(angular.correlate(*args))

    x = jnp.asarray(np.random.default_rng(904).normal(size=(4, 40)))
    for transform in (jax.jacfwd, lambda f: jax.grad(lambda z: jnp.sum(f(z) ** 2))):
        measured = jax.jit(transform(lambda z: run(z, True)))(x)
        expected = jax.jit(transform(lambda z: run(z, False)))(x)
        np.testing.assert_allclose(measured, expected, rtol=1e-10, atol=1e-12)
