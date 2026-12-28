"""Evaluate the actual CUDA row expressions as serial C++ against the ABCMB RHS."""

import argparse
import ctypes
import json
from pathlib import Path
import subprocess
import tempfile

import jax
import jax.numpy as jnp
import numpy as np

from research.planck.hmc.operator.device.coefficients import Grid, background_fields, table
from research.planck.hmc.operator.device.source import hierarchy_source, validate

HOST = r"""
extern "C" void build(double* mat, const double* p, double k, int rsa) {
    const bool ufa = k*p[TAU] > UFA_TRIGGER;
    const bool fluid = k*p[TAU] > EFA_TRIGGER;
    Row<double> rows[103];
    for (int i=0; i<103; ++i) {
        rows[i] = hierarchy(p,k,i,rsa,ufa,fluid,false);
        if (rsa) substitute_radiation(rows[i],p,k*k,i);
    }
    double unit[103] = {};
    for (int j=0; j<103; ++j) {
        unit[j] = 1.;
        auto v = rows[j];
        for (int i=0; i<103; ++i) {
            auto a = rows[i];
            double x = a.h*v.vh + a.eta*v.veta + a.drag*v.vdrag + a.pol*v.vpol;
            if (i == j) x += a.diag;
            if (i == j+1) x += a.lower;
            if (i == j-1) x += a.upper;
            if (fluid && i >= FLUID) x += corrections(p, unit, i, k*k);
            mat[i*103+j] = x;
        }
        unit[j] = 0.;
    }
}

extern "C" void sample(double* out, const double* table, int index, double f) {
    for (int j=0; j<STRIDE; ++j)
        out[j] = interpolate(table + STRIDE*index, j, f);
}
"""


def library():
    with tempfile.TemporaryDirectory() as root:
        path = Path(root)/"host.so"
        source = "#define __device__\n#define __forceinline__ inline\n" + hierarchy_source() + HOST
        subprocess.run(["c++", "-std=c++17", "-O3", "-shared", "-fPIC", "-x", "c++",
                        "-", "-o", path], check=True, text=True, input=source)
        lib = ctypes.CDLL(str(path))
    array = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    lib.build.argtypes = [array, array, ctypes.c_double, ctypes.c_int]
    lib.sample.argtypes = [array, array, ctypes.c_int, ctypes.c_double]
    lib.build.restype = lib.sample.restype = None
    return lib


def compare(lib, grid, knots, k, cut, times, fields, matrix, results):
    assert fields.shape == (*times.shape, 64) and matrix.shape == (*times.shape, 103, 103)
    assert np.isfinite(matrix).all() and np.isfinite(fields).all()
    for bi, ki in np.ndindex(times.shape):
        t = times[bi, ki]
        q = k[ki]
        rsa = t > cut[bi, ki]
        exact = fields[bi, ki]
        code = int(q*exact[0] > 30) + 2*int(q*exact[0] > 31) + 4*int(rsa)
        out = results.setdefault(str(code), {"count": 0})
        out["count"] += 1
        ref = matrix[bi, ki]
        p = (t+20.)*grid.rate
        idx = int(np.floor(p))
        shared = np.empty_like(exact)
        assert idx+1 >= 0 and idx+6 < grid.size
        lib.sample(shared, knots[bi], idx+1, p-idx)
        for label, values in (("direct", exact), ("interpolated", shared)):
            test = np.empty_like(ref)
            lib.build(test, values, q, int(rsa))
            assert np.isfinite(test).all()
            diff = np.abs(test-ref)/(1.+np.abs(ref))
            if diff.max() > out.get(label, -1.):
                out[label] = float(diff.max())
                out[label+"_worst"] = [float(t), float(q), *map(int, np.unravel_index(diff.argmax(), diff.shape))]


def run(rate):
    from boltzmann import prepare, stages
    from research.planck.hmc.operator.trajectory import HERE, initial
    x = jnp.asarray(json.loads((HERE.parent/"stage/points.json").read_text())["seed_x"])[:, :6]
    model = prepare(x, grid="sparse", indexed_saves=True, implicit_jvp="shared",
                    compact_history=True, row_major=True)
    pe = model.PE
    validate(pe)
    k = pe.k_axis_perturbations
    _, (background, _, _) = stages(model)
    (bg, params), _, _ = background(x, False)
    start, cut, _ = initial(pe, bg, params, k)
    grid = Grid(rate)
    knots = np.asarray(jax.jit(jax.vmap(lambda a, p: table(pe, grid, a, p)))(bg, params))

    def one(t, q, r, b, p):
        jac = jax.jacfwd(lambda y: pe.get_derivatives(t, y, (q, b, p, r)))(jnp.zeros(103))
        return jac, background_fields(pe, t, b, p)

    rows = jax.jit(jax.vmap(jax.vmap(one, (0, 0, 0, None, None)), (0, None, 0, 0, 0)))
    rng = np.random.default_rng(435)
    times = [np.full(start.shape, t) for t in
             (-10., -9., -7.113, -7., -6.4, -5.728, -3.25, -2.22, -1.23, -.113, 0.)]
    times.extend(rng.uniform(start, 0) for _ in range(7))
    results = {}
    lib = library()
    for t in times:
        matrix, fields = jax.device_get(rows(t, k, cut, bg, params))
        compare(lib, grid, knots, np.asarray(k), np.asarray(cut), t, fields, matrix, results)
    if set(results) != {"0", "1", "3", "7"} or any(v["direct"] > 1e-9 for v in results.values()):
        raise ArithmeticError(results)
    return dict(rate=rate, errors=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rate", type=int, default=512)
    opts = parser.parse_args()
    opts.output.write_text(json.dumps(run(opts.rate), indent=2, allow_nan=False) + "\n")
