"""Exercise the grouped CUDA address calculation and the JAX batching contract."""

import ctypes
import shutil
import subprocess

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from . import angular_batch as grid
from . import angular_bench, angular_ffi
from .test_angular_blocks import geometry
from .test_angular_ffi import host_launch


def compiled(tmp, columns, fold, *, attenuation="exp"):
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
        + grid.source(columns, attenuation=attenuation)
        + f"\n#define FOLD {fold}\n"
        + """
extern "C" void run(const double* d,const double* m,const double* p,const double* a,
                    double* out,int n,int nt,int nl,int w) {
  for(int t=0;t<nt;t++) for(int g=0;g<(nl+SPAN-1)/SPAN;g++)
    for(int b=0;b<(n+FOLD-1)/FOLD;b++) for(int s=0;s<FOLD;s++) {
      const int row=b*FOLD+s;
      if(row>=n) continue;
      for(int lane=0;lane<w;lane++) batch_piece(d,m,p,a,out,nl,nt,w,row,t,g,lane);
    }
}
"""
    )
    path = tmp / f"batch-{columns}-{fold}-{attenuation}.so"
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
    fn = ctypes.CDLL(str(path)).run
    fn.restype = None
    fn.argtypes = [np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")] * 5 + [
        ctypes.c_int
    ] * 4

    def execute(table, mult, powers, angles):
        nt, _, nl, w = table.shape
        spec = grid.layout(table, mult, powers, angles, columns, fold)
        out = np.full(spec.shape, np.nan)
        fn(
            *(np.ascontiguousarray(x) for x in (table, mult, powers, angles)),
            out,
            len(powers),
            nt,
            nl,
            w,
        )
        return out

    return execute


def checked_launch(tmp, cols, fold, calls, *, attenuation="exp"):
    execute = compiled(tmp, cols, fold, attenuation=attenuation)

    def batch(table, mult, powers, angles):
        spec = grid.layout(table, mult, powers, angles, cols, fold)

        def call(*args):
            calls.append(tuple(x.shape for x in args))
            return execute(*args)

        return jax.pure_callback(call, spec, table, mult, powers, angles, vmap_method="sequential")

    return grid.across_skies(batch)


@pytest.mark.parametrize("cols,fold", [(1, 1), (1, 2), (2, 1), (7, 2)])
def test_one_batch_multiple_skies(tmp_path, cols, fold):
    rng = np.random.default_rng(290)
    calls = []
    grouped = checked_launch(tmp_path, cols, fold, calls)
    direct = host_launch(tmp_path, cols)
    # Non-aligned multipole count, two angle tiles and an odd row count.
    nt, nl, w, n = 2, 51, 33, 3
    t, m, p, a = (
        rng.normal(size=s)
        for s in [(nt, 12, nl, w), (nl, 12), (n, 3 * cols, nl), (n, nt, 14 if cols == 1 else 42, w)]
    )
    expected = np.stack([direct(t, m, u, v) for u, v in zip(p, a, strict=True)])
    actual = jax.jit(jax.vmap(grouped, in_axes=(None, None, 0, 0)))(t, m, p, a)
    np.testing.assert_array_equal(actual, expected)
    assert calls == [(t.shape, m.shape, p.shape, a.shape)]
    np.testing.assert_array_equal(grouped(t, m, p[0], a[0]), expected[0])
    mixed = jax.jit(jax.vmap(grouped, in_axes=(None, None, 0, None)))(t, m, p, a[1])
    np.testing.assert_array_equal(mixed, np.stack([direct(t, m, u, a[1]) for u in p]))
    with pytest.raises(ValueError):
        jax.vmap(grouped, in_axes=(0, None, 0, 0))(np.stack([t] * n), m, p, a)


@pytest.mark.parametrize("joint", [True, False])
def test_full_projection_uses_one_launch_and_retains_derivatives(tmp_path, joint):
    geom = geometry(73, 59)
    data = np.random.default_rng(394).normal(size=(7, 3, 4, 73))
    data[:, :, 3] *= 1.0e-13
    values = jnp.array(data)
    calls = []
    launch = checked_launch(tmp_path, 7 if joint else 1, 2, calls)
    if joint:
        projected = angular_bench.projection("columns", True, 54, launch)
    else:
        projected = angular_bench.projection("fused", False, 54, angular_ffi.differentiated(launch))
    result = projected(geom, values)
    expected = angular_bench.projection("control", joint, 54)(geom, values)
    for x, y in zip(result, expected, strict=True):
        np.testing.assert_allclose(x, y, rtol=5e-11, atol=0.5)
    assert len(calls) == 1 and calls[0][2][0] == 3
    assert calls[0][0] == geom[0].shape


def test_kernel_contract():
    for cols in (1, 7):
        for fold in (1, 2):
            unit = grid.translation_unit(cols, fold)
            assert "batch_piece" in unit and "@FOLD@" not in unit
    with pytest.raises(ValueError):
        grid.translation_unit(1, 3)
    with pytest.raises(ValueError):
        grid.layout(
            *(
                jax.ShapeDtypeStruct(s, jnp.float64)
                for s in [(1, 12, 403, 256), (403, 12), (2, 3, 403), (2, 1, 14, 256)]
            ),
            1,
            2,
        )


@pytest.mark.parametrize("cols", [1, 7])
def test_attenuation_on_physical_multipoles(tmp_path, cols):
    """Cover the full multipole range, small angles, span restarts and a partial tail."""
    from .angular_blocks import multipoles

    rng = np.random.default_rng(904)
    nl = 3761
    width = 7
    t = rng.normal(size=(1, 12, nl, width))
    m = np.asarray(multipoles(jnp.arange(2, nl + 2, dtype=jnp.float64)))
    powers = rng.normal(size=(2, 3 * cols, nl))
    a = rng.normal(size=(2, 1, 14 if cols == 1 else 42, width))
    a[:, :, 0] = [0.0, 1.0e-18, 3.9e-13, 1.1e-9, 5.0e-8, 8.1e-7, 1.0e-5]
    args = t, m, powers, a
    exact = compiled(tmp_path, cols, 2)(*args)
    for method, tol in (("ratio", 2e-13), ("offset", 2e-14)):
        actual = compiled(tmp_path, cols, 2, attenuation=method)(*args)
        assert np.isfinite(actual).all()
        np.testing.assert_array_equal(actual[..., 0], exact[..., 0])
        # Compare every component separately. Cancellation in one interval
        # can drive its absolute sum to zero even for an accurate kernel.
        scale = np.max(np.abs(exact), axis=(0, 1, 2), keepdims=True)
        assert np.all(np.abs(actual - exact) <= tol * scale)
    with pytest.raises(ValueError, match="attenuation"):
        grid.source(cols, attenuation="unknown")
