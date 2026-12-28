"""Compile event code on the host and exercise time and derivative conventions."""

import argparse
import ctypes
import subprocess

import numpy as np
import pytest

from research.planck.hmc.operator.device.options import Evolution
from research.planck.hmc.operator.device.source import HERE, hierarchy_source


def test_new_options_are_explicit():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cuda-evolution", action="store_true")
    parser.add_argument("--warp-evolution", action="store_true")
    Evolution.arguments(parser)
    assert Evolution.parse(parser.parse_args([]), parser) == Evolution()
    cmd = ["--ode-method", "rodas5p", "--align-events", "--descending"]
    with pytest.raises(SystemExit):
        Evolution.parse(parser.parse_args(cmd), parser)
    with pytest.raises(SystemExit):
        Evolution.parse(parser.parse_args(cmd+["--cuda-evolution"]), parser)
    opts = parser.parse_args(cmd+["--cuda-evolution", "--warp-evolution"])
    assert Evolution.parse(opts, parser) == Evolution("rodas5p", True, True)
    with pytest.raises(SystemExit):
        Evolution.parse(parser.parse_args(["--cuda-evolution", "--register-factors"]), parser)
    cfg = Evolution.parse(parser.parse_args(
        ["--cuda-evolution", "--warp-evolution", "--register-factors"]), parser)
    assert cfg.register_factors and cfg.method == "kvaerno5" and not cfg.align_events
    args = ["--cuda-evolution", "--warp-evolution", "--pcr-precision", "mixed"]
    cfg = Evolution.parse(parser.parse_args(args), parser)
    assert cfg.register_factors and cfg.pcr_precision == "mixed"
    with pytest.raises(SystemExit):
        Evolution.parse(parser.parse_args(args+["--phase-limit"]), parser)
    assert Evolution.parse(parser.parse_args(args+cmd+["--phase-limit"]), parser).phase_limit


def test_refinement_is_opt_in_and_incompatible_with_phase_limit():
    parser = argparse.ArgumentParser()
    Evolution.arguments(parser)
    default = Evolution.parse(parser.parse_args([]), parser)
    assert "refinement" not in default.options()
    flags = ["--ode-method", "rodas5p", "--align-events", "--ode-refinement", "2"]
    assert Evolution.parse(parser.parse_args(flags), parser).options()["refinement"] == 2
    with pytest.raises(SystemExit):
        Evolution.parse(parser.parse_args(flags+["--phase-limit"]), parser)
    with pytest.raises(SystemExit):
        parser.parse_args(["--ode-refinement", "3"])


def event_library(tmp_path):
    structs = (HERE/"evolve.cu").read_text().split("@EVENTS@")[0]
    source = """
#include <cmath>
#define __device__
#define __forceinline__ inline
#define __syncthreads()
struct {int x;} threadIdx;
constexpr int RATE=512, NC=2;
""" + hierarchy_source()+structs+(HERE/"events.cu").read_text()+"""
extern "C" int locate(const double* a,int stride,double k,double start,
                      double cut,double* out) {
    Events e{};
    BackgroundInput bg{};
    bg.column_stride=stride;
    bg.knots=a;
    bg.k=k;
    bg.cut=cut;
    bg.dstart[1]=.75;
    int status=0;
    for (int j : {1,2,0}) {
        threadIdx.x=j;
        find_events(e,bg,start,&status);
    }
    for (int j=0;j<5;++j) {
        out[j]=e.t[j];
        out[j+5]=e.tangent[1][j];
        out[j+10]=e.region(e.t[j]);
    }
    transport(e,bg,.25*e.t[0]+.75*e.t[1],.1*(e.t[1]-e.t[0]));
    out[15]=bg.shift[1];
    out[16]=bg.step[1];
    return status;
}
"""
    path = tmp_path/"event.so"
    subprocess.run(["c++", "-std=c++17", "-O2", "-shared", "-fPIC", "-x", "c++",
                    "-", "-o", path], input="#include <initializer_list>\n"+source,
                   check=True, text=True)
    lib = ctypes.CDLL(str(path))
    arr = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    lib.locate.argtypes = [arr, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double, arr]
    lib.locate.restype = ctypes.c_int
    return lib


def test_implicit_boundary_and_collapsed_segments(tmp_path):
    lib = event_library(tmp_path)
    grid = (np.arange(10254)-3)/512.-20.
    table = np.zeros((2, len(grid), 64))
    table[0, :, 0] = 14000.*np.exp(.5*grid)
    table[1, :, 0] = .3*table[0, :, 0]
    out = np.empty(17)

    def check(k, cut):
        return lib.locate(table, table[0].size, k, -14., cut, out)

    assert check(.05, -2.) == 0
    roots = 2.*np.log(np.array([30., 31.])/(.05*14000.))
    np.testing.assert_allclose(out[:5], [-14., *roots, -2., 0.], atol=1.e-13, rtol=0.)
    np.testing.assert_allclose(out[5:10], [.75, -.6, -.6, 0., 0.], atol=3.e-12, rtol=0.)
    np.testing.assert_array_equal(out[10:15], [0, 1, 2, 3, 3])
    np.testing.assert_allclose(out[15:], [.25*.75-.75*.6, -.135], atol=3.e-12, rtol=0.)
    assert check(.001, 1.) == 0
    np.testing.assert_array_equal(out[1:5], np.zeros(4))
    np.testing.assert_array_equal(out[6:10], np.zeros(4))
    assert check(.05, 0.) == 0
    np.testing.assert_array_equal(out[3:5], [0., 0.])
    assert check(.05, -8.) == 9
