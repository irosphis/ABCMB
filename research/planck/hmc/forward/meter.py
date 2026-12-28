"""Measure where aligned Rodas5P trials spend cycles, outside the production path."""

import time

import jax
import numpy as np

from research.planck.hmc.operator.device.source import kernel_source


LABELS = ("initial_assembly", "factor", "time_derivative", "assembly_and_transport",
          "field", "solve", "tangent_field", "tangent_solve", "control", "dense_output")
REGIONS = ("full", "massless_fluid", "both_fluids", "radiation_streaming")
COUNTERS = len(LABELS)+1


def instrument(source):
    """Compile a separate kernel. No clock reads are added to normal evaluations."""
    if "#define RODAS 1" not in source or "constexpr int ALIGN_EVENTS = 1;" not in source:
        raise ValueError("The cycle breakdown requires event-aligned Rodas5P")

    def patch(pattern, replacement):
        nonlocal source
        if source.count(pattern) != 1:
            raise RuntimeError(f"Unexpected kernel layout near {pattern!r}")
        source = source.replace(pattern, replacement)

    def after(label, line):
        patch(line, line+f"\n        w.meter.tick({LABELS.index(label)});")

    code = r"""
struct TrialMeter {
    using U64 = unsigned long long;
    U64 counts[4][@COUNT@], last;
    int phase;
    __device__ __forceinline__ void begin(int region) {
        __syncthreads();
        if (threadIdx.x==0) {
            phase=region;
            ++counts[region][@COUNT@-1];
            last=clock64();
        }
    }
    __device__ __forceinline__ void tick(int key) {
        __syncthreads();
        if (threadIdx.x==0) {
            U64 now=clock64();
            counts[phase][key]+=now-last;
            last=now;
        }
    }
};
""".replace("@COUNT@", str(COUNTERS))
    patch("struct Work {", code+"\nstruct Work {\n    TrialMeter meter;")
    patch("int width, int rows, int samples\n) {",
          "int width, int rows, int samples, unsigned long long* counters\n) {")
    patch("    int index = 0;", """
    if (threadIdx.x==0) w.meter=TrialMeter{};
    int index = 0;""")
    patch("        const double t = ctrl.t, end = ctrl.end;",
          "        w.meter.begin(w.region);\n        const double t = ctrl.t, end = ctrl.end;")
    after("initial_assembly", "assemble(w,bg,t,wt,scale);")
    after("factor", "assemble_stage(w,bg,t,wt,scale,local);")
    after("time_derivative", "for(int c=0;c<NC;++c) base[c]=y[c];")
    patch("            double rhs=evaluate(w,wave,base[0])",
          "            w.meter.tick(3);\n            double rhs=evaluate(w,wave,base[0])")
    after("field", "for(int j=0;j<7;++j) if (j<s) sum+=R_C[8*s+j]*k[0][j];")
    after("solve", "k[0][s]=warp_solve(w.node,scale*rhs+GAMMA*sum,w.scratch,local,w.leading);")
    after("tangent_field", "double dr=scale*field+GAMMA*dsum+(dh/dt)*(k[0][s]-GAMMA*sum);")
    after("tangent_solve", "k[c][s]=warp_solve(w.node,dr,w.scratch,local,w.leading);")
    after("control", "bool keep = adjust(ctrl, w, i < N ? norm : 0., cut, samples);")
    end = """        __syncthreads();
    }
    if (i == 0) {
        stats[4*b]"""
    patch(end, """        w.meter.tick(9);
        __syncthreads();
    }
    if (threadIdx.x==0) {
        for (int r=0;r<4;++r) for (int c=0;c<@COUNT@;++c)
            counters[(b*4+r)*@COUNT@+c]=w.meter.counts[r][c];
    }
    if (i == 0) {
        stats[4*b]""".replace("@COUNT@", str(COUNTERS)))
    return source


def study(pe, grid, method, args, waves, expected, history, repeats=3):
    """Return regional counts, relative shares and separate uninstrumented times."""
    import cupy as cp

    nc, batch, width = args[1].shape
    n = args[-1].shape[-1]
    blocks = batch*width
    source = kernel_source(pe, grid, nc-1, warp=True, **method.options())
    buffers = [jax.device_put(a, history.device) for a in (*args, waves)]
    inputs = [cp.ascontiguousarray(cp.from_dlpack(a)) for a in jax.block_until_ready(buffers)]
    result = cp.empty(history.shape, cp.float64)
    stats = cp.empty((batch, width, 4), cp.int32)
    values = (*inputs, result, stats, np.int32(width), np.int32(grid.size), np.int32(n))
    raw = cp.zeros((batch, width, 4, COUNTERS), cp.uint64)
    report = dict(labels=LABELS, regions=REGIONS)
    data = []
    for name, code, launch in [("plain", source, values),
                                ("metered", instrument(source), (*values, raw))]:
        fn = cp.RawKernel(code, "evolve", options=("--std=c++17",))
        samples = []
        for i in range(repeats+1):
            cp.cuda.get_current_stream().synchronize()
            t = time.perf_counter()
            fn((blocks,), (128,), launch)
            cp.cuda.get_current_stream().synchronize()
            samples.append(time.perf_counter()-t)
            current = stats.get()
            if np.any(current[..., 0]) or not np.all(current[..., 3] == n):
                raise ArithmeticError("Invalid profile history")
            if name == "metered" and i:
                count = raw.get()
                np.testing.assert_array_equal(count[..., -1].sum(axis=-1), current[..., 1])
                data.append(count)
        delta = cp.abs(result-cp.from_dlpack(jax.block_until_ready(history)))
        report[name] = dict(cold_s=samples[0], warm_s=samples[1:],
                            registers=int(fn.num_regs), shared_bytes=int(fn.shared_size_bytes),
                            local_bytes=int(fn.local_size_bytes),
                            changed_status=int((expected != current).any(axis=-1).sum()),
                            max_abs=float(delta.max()))
    counts = np.stack(data)
    cycles = counts[..., :-1].sum(axis=(0, 1, 2), dtype=np.float64)
    report["relative_cost"] = dict(zip(LABELS, (cycles.sum(axis=0)/cycles.sum()).tolist()))
    report["relative_region"] = dict(zip(REGIONS, (cycles.sum(axis=1)/cycles.sum()).tolist()))
    warm = [np.median(report[key]["warm_s"]) for key in ("metered", "plain")]
    report["slowdown"] = float(warm[0]/warm[1])
    return report, counts
