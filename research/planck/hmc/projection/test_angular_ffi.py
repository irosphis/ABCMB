"""Replay the CUDA body as C++ and test its derivative rule on CPU."""

import ctypes
import shutil
import subprocess

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from . import angular, angular_columns
from . import angular_blocks as ab
from . import angular_ffi as op
from .test_angular_blocks import geometry


def compile_body(tmp, columns=1):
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
        + op.source(columns)
        + """
extern "C" void replay(const double* d, const double* m, const double* p,
  const double* a, double* out, int tiles,int nl,int width) {
  for (int t=0;t<tiles;t++) {
    const int count=(nl+SPAN-1)/SPAN;
    for (int i=0;i<count;i++)
      for(int lane=0;lane<width;lane++)
        piece(d+t*12*nl*width,m,p,a+t*FACTORS*width,out+(t*count+i)*4*ROWS*width,
              SPAN*i,min(nl,SPAN*(i+1)),nl,width,lane);
  }
}
"""
    )
    path = tmp / f"sum-{columns}.so"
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


def host_launch(tmp, columns):
    """Run the complete multipole body on CPU with the CUDA buffer layout."""
    call = compile_body(tmp, columns)

    def launch(d, mult, powers, angles):
        nt, nfield, nl, width = d.shape
        assert nfield == 12 and mult.shape == (nl, 12)
        assert powers.shape == (3 * columns, nl)
        assert angles.shape == (nt, 42 if columns > 1 else 14, width)
        nrows = columns + 2 if columns > 1 else 1
        shape = (nt, (nl + op.SPAN - 1) // op.SPAN, 4 * nrows, width)
        result = np.full(shape, np.nan)
        inputs = (d, mult, powers, angles)
        call(*(np.ascontiguousarray(x) for x in inputs), result, nt, nl, width)
        return jnp.asarray(result)

    return launch


@pytest.mark.parametrize("count", [2, 7])
def test_packed_columns(count, tmp_path):
    geom = geometry(73, 59)
    x = np.random.default_rng(300).normal(size=(count, 4, 73))
    # Include a direction changing only the deflections.
    x[:, 3] *= 1e-13
    x[-1, :3] = 0
    data = jnp.asarray(x)
    launch = host_launch(tmp_path, count)
    result = angular_columns.apply(geom, data[:, :3], data[:, 3], 54, launch)

    def original(z):
        t, te, ee, _, bb = angular.correlate(geom, z[:3], z[3], 54)
        return jnp.stack((t, ee, bb, te))

    y, dy = jax.vmap(lambda v: jax.jvp(original, (data[0],), (v,)), out_axes=(None, 0))(data[1:])
    np.testing.assert_allclose(result[0], y, rtol=3e-11, atol=2e-13)
    np.testing.assert_allclose(result[1:], dy, rtol=3e-11, atol=2e-13)
    with pytest.raises(ValueError):
        angular_columns.apply(geom, data[:, :3], data[1:, 3], 54, launch)


def replay(tmp, path, out):
    """Validate the JIT graph at physical dimensions with host launches."""
    from . import angular_bench

    def implementation(columns):
        call = host_launch(tmp, columns)
        rows = 1 if columns == 1 else columns + 2

        def launch(table, mult, powers, angles):
            nt, _, nl, width = table.shape
            shape = (nt, (nl + op.SPAN - 1) // op.SPAN, 4 * rows, width)
            return jax.pure_callback(
                call,
                jax.ShapeDtypeStruct(shape, jnp.float64),
                table,
                mult,
                powers,
                angles,
                vmap_method="sequential",
            )

        return launch

    return angular_bench.run(path, out, 0, False, host_launcher=implementation)


if __name__ == "__main__":
    import sys
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as directory:
        replay(Path(directory), Path(sys.argv[1]), Path(sys.argv[2]))
