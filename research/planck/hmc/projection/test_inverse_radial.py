"""Host replay of the complete FP64 CUDA kernel, including moving distances."""

import ctypes
import shutil
import subprocess

import numpy as np
import pytest

from .debye_pair import LIMIT
from .local import initial_values
from .panels import PANELS
from .radial import polarization_stops, radial_source


def kernel(path, mode, columns):
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("The host replay needs a C++ compiler")
    source = (
        """
#include <cmath>
#define __device__
#define __forceinline__ inline
#define __global__
struct Dim { int x,y,z; };
Dim blockIdx,threadIdx,blockDim;
using namespace std;
"""
        + radial_source(columns, mode)[0]
        + """
extern "C" void apply(
    const double* q, const double* d, const double* k, const double* s,
    const double* t, const LocalReal* nodes,
#ifdef SPIN_WINDOW
    const int* stops,
#endif
    double* out,
    int batch, int nk, int nt, int nl, int size
) {
    blockDim = {128,1,1};
    for (int b=0; b<batch; ++b)
        for (int l=0; l<nl; ++l)
            for (int i=0; i<nk; ++i) {
                blockIdx = {i/128,l,b};
                threadIdx = {i%128,0,0};
                radial(q,d,k,s,t,nodes,
#ifdef SPIN_WINDOW
                       stops,
#endif
                       out,batch,nk,nt,nl,size);
            }
}
"""
    )
    lib = path / f"{mode}-{columns}.so"
    subprocess.run(
        [
            compiler,
            "-x",
            "c++",
            "-O2",
            "-ffp-contract=off",
            "-shared",
            "-fPIC",
            "-",
            "-o",
            str(lib),
        ],
        input=source,
        text=True,
        check=True,
    )
    call = ctypes.CDLL(str(lib)).apply
    call.restype = None
    call.argtypes = [np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")] * 7 + [
        ctypes.c_int
    ] * 5
    if mode == "spin64":
        index = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
        call.argtypes = [*call.argtypes[:6], index, *call.argtypes[6:]]
    if mode in PANELS and PANELS[mode].compact:
        types = list(call.argtypes)
        types[5] = np.ctypeslib.ndpointer(np.uint64, flags="C_CONTIGUOUS")
        call.argtypes = types
    return call


@pytest.mark.parametrize("columns", (1, 2, 5))
def test_inverse_columns(tmp_path, columns):
    rng = np.random.default_rng(549)
    specs = np.array(
        [
            [2.0, 3.0, 0.0, 29.71, 0.0, 28.096, 0.0, 32.773],
            [125.0, 9644.0, 78.0, 170.0, 81.0, 171.0, 84.0, 172.0],
            [3770.0, 8705927.0, 3673.0, 3914.0, 3679.0, 3919.0, 3680.0, 3921.0],
        ]
    )
    # Straddle each native transition and both polynomial endpoints.
    cut = np.unique(np.r_[specs[:, 2:].ravel(), 4.0, 128.0, LIMIT])
    cut = cut[cut > 0.0]
    edge = np.r_[np.nextafter(cut, 0.0), cut, np.nextafter(cut, np.inf)]
    chi = np.sort(np.r_[edge, np.geomspace(0.08, 15100.0, 36)])[::-1]
    k = np.array([0.001, 0.05, 0.22, 0.4, 1.0])
    nb, nt, nl = 2, len(chi), len(specs)
    values = rng.normal(size=(columns, nb, 4, nt, len(k)))
    distances = rng.normal(size=(columns, nb, nt))
    distances[0] = np.stack((chi, 0.993 * chi))
    table = rng.normal(size=(nl, 3, 50))
    outputs = []
    for mode in (
        "packed64",
        "inverse64",
        "ordered64",
        "crossing64",
        "medium64",
        "short64",
        *PANELS,
    ):
        nodes = np.ascontiguousarray(initial_values(specs, mode))
        call = kernel(tmp_path, mode, columns)
        out = np.full((columns, nb, 2, nl, len(k)), np.nan)
        d = distances if mode == "packed64" else np.concatenate((distances, 1.0 / distances[:1]))
        call(values, d, k, specs, table, nodes, out, nb, len(k), nt, nl, table.shape[-1])
        assert np.isfinite(out).all()
        outputs.append(out)
    packed, inverse, ordered, crossing, medium, short, blocks, r6, r4 = outputs
    np.testing.assert_array_equal(inverse, ordered)
    # Irregular suffixes on the quadrupole and E fields, including a pair
    # with no polarization, an internal hole and tangent-only late support.
    spin = kernel(tmp_path, "spin64", columns)
    control = kernel(tmp_path, "ordered64", columns)
    distances = np.concatenate((distances, 1.0 / distances[:1]))
    nodes = np.ascontiguousarray(initial_values(specs, "ordered64"))
    for b in range(nb):
        for i, end in enumerate([0, 1, nt // 3, nt // 2, nt]):
            values[:, b, 2:, end:, i] = 0.0
    values[:, :, 2:, 2:5, :] = 0.0
    if columns > 1:
        values[-1, 0, 2, nt // 2, 2] = 1.0
        values[1, 1, 3, nt // 3, 0] = 0.01
    stops = np.asarray(polarization_stops(values))
    for b in range(nb):
        for i in range(len(k)):
            selected = np.flatnonzero((values[:, b, 2:, :, i] != 0).any(axis=(0, 1)))
            assert stops[b, i] == (selected[-1] + 1 if selected.size else 0)
    ref, measured = (np.full_like(ordered, np.nan) for _ in range(2))
    inputs = values, distances, k, specs, table, nodes
    dims = nb, len(k), nt, nl, table.shape[-1]
    control(*inputs, ref, *dims)
    spin(*inputs, stops, measured, *dims)
    assert np.isfinite(measured).all()
    np.testing.assert_array_equal(measured, ref)
    for variant in (inverse, crossing, medium, short, blocks):
        for ref, candidate in zip(packed, variant, strict=True):
            np.testing.assert_allclose(candidate, ref, rtol=3.0e-13, atol=2.0e-13)
    for variant, tolerance in ((r6, 5e-12), (r4, 5e-10)):
        for ref, candidate in zip(blocks, variant, strict=True):
            np.testing.assert_allclose(candidate, ref, rtol=tolerance, atol=tolerance)


def test_polarization_stops_keep_nonfinite_late_sources():
    values = np.zeros((5, 1, 4, 13, 6))
    values[0, 0, 3, 0, 0] = 1.0
    values[0, 0, 2, 3, 1] = float("nan")
    values[2, 0, 3, 12, 2] = np.inf
    values[4, 0, 2, 1, 3] = 1.0e-27
    values[0, 0, :2, :, 4:] = 1.0
    np.testing.assert_array_equal(polarization_stops(values), [[1, 4, 13, 2, 0, 0]])
    with pytest.raises(ValueError):
        polarization_stops(values[:, :, :2])
