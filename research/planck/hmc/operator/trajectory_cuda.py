"""Optional FP64 CUDA replay. One block advances a complete 103-component mode."""

from pathlib import Path
import time

import numpy as np

# Each active lane owns one row. Inactive lanes participate in all warp
# reductions and block barriers. The shared buffers are reused only after
# all readers have completed. No CUDA dependency is needed for CPU runs.
COMMON = r"""
constexpr int N = 103;
constexpr int WIDTH = 128;
__constant__ double LOWER[36] = { @LOWER@ };
__constant__ double ERROR[7] = { @ERROR@ };

__device__ __forceinline__ double entry(const double* a, int row, int i) {
    return i < N ? a[row*N+i] : 0.;
}

__device__ __forceinline__ double coupled(
    const double* a, double x, int offset, double* scratch
) {
    const int i = threadIdx.x;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        double v = entry(a, 7+c, i)*x;
        #pragma unroll
        for (int stride = 16; stride; stride >>= 1)
            v += __shfl_down_sync(0xffffffff, v, stride);
        if ((i & 31) == 0) scratch[4*c+(i >> 5)] = v;
    }
    __syncthreads();
    double y = 0.;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        const double* p = scratch+4*c;
        y += entry(a, offset+c, i)*((p[0]+p[1])+(p[2]+p[3]));
    }
    __syncthreads();
    return y;
}

__device__ __forceinline__ double field(
    const double* a, double x, double* state, double* scratch
) {
    const int i = threadIdx.x;
    state[i] = x;
    __syncthreads();
    double result = entry(a, 1, i)*x;
    if (i > 0 && i < N) result += entry(a, 0, i)*state[i-1];
    if (i+1 < N) result += entry(a, 2, i)*state[i+1];
    return result + coupled(a, x, 3, scratch);
}

__device__ __forceinline__ double inverse(
    const double* a, double x, double* state, double* scratch
) {
    const int i = threadIdx.x;
    #pragma unroll
    for (int level = 0; level < 5; ++level) {
        const int stride = 1 << level;
        state[i] = x;
        __syncthreads();
        if (i >= stride && i < N) x += entry(a, 11+2*level, i)*state[i-stride];
        if (i+stride < N) x += entry(a, 12+2*level, i)*state[i+stride];
        __syncthreads();
    }
    x *= entry(a, 21, i);
    return x + coupled(a, x, 22, scratch);
}

"""

SOURCE = COMMON + r"""
@NODE_SOLVER@

extern "C" __global__ void advance(
    const double* __restrict__ coeff, const double* __restrict__ initial,
    double* __restrict__ output, double dt, double scale, int first, int count
#ifdef FACTOR_LOCAL
    , int* invalid
#endif
) {
#ifdef FACTOR_LOCAL
    constexpr int ROWS = 11;
    __shared__ double node[26*N];
    __shared__ double work[7*WIDTH];
#else
    constexpr int ROWS = 26;
#endif
    __shared__ double state[WIDTH];
    __shared__ double scratch[16];
    const int i = threadIdx.x;
    const int b = blockIdx.x;
    const int batch = gridDim.x;
    const double* start = first == 0 ? initial + b*N
        : output + ((first-1)*batch+b)*9*N;
    double y = i < N ? start[i] : 0.;
    for (int step = first; step < first+count; ++step) {
        const int index = step*batch+b;
        const double* table = coeff + index*6*ROWS*N;
        double* dest = output + index*9*N;
        double f[7];
        f[0] = field(table, y, state, scratch);
        double base = y;
        double penalty = 0.;
        #pragma unroll
        for (int s = 0; s < 6; ++s) {
#ifdef FACTOR_LOCAL
            if (s < 5) factor_node(table + (s+1)*ROWS*N, scale, node, work, invalid);
            const double* a = node;
#else
            const double* a = table + (s < 5 ? s+1 : 5)*ROWS*N;
#endif
            double transport = 0.;
            #pragma unroll
            for (int j = 0; j < 6; ++j)
                if (j <= s) transport += LOWER[6*s+j]*f[j];
            base = y + dt*transport;
            double rhs = field(a, base, state, scratch);
            double u = inverse(a, rhs, state, scratch);
            double residual = u - field(a, base+scale*u, state, scratch);
            double update = inverse(a, residual, state, scratch);
            f[s+1] = u-update;
            penalty += fabs(scale*update);
        }
        y = base + scale*f[6];
        double error = 0.;
        #pragma unroll
        for (int j = 0; j < 7; ++j) {
            error += ERROR[j]*f[j];
            if (i < N) dest[(2+j)*N+i] = dt*f[j];
        }
        if (i < N) {
            dest[i] = y;
            dest[N+i] = fabs(dt*error)+100.*penalty;
        }
    }
}
"""


def tableau(cuda, tab):
    lower = np.zeros((6, 6))
    for i, row in enumerate(tab.a_lower):
        lower[i, :i+1] = row

    def values(a):
        return ", ".join(format(float(x), ".17g") for x in a.ravel())

    return cuda.replace("@LOWER@", values(lower)).replace("@ERROR@", values(tab.b_error))


def source(tab, *, local=False):
    solver = ""
    if local:
        solver = "#define FACTOR_LOCAL\n" + Path(__file__).with_name("factor.cu").read_text()
    cuda = SOURCE.replace("@NODE_SOLVER@", solver)
    return tableau(cuda, tab)


def benchmark(coeff, initial, dt, tab, controls, *, fields=None):
    import jax
    import cupy as cp

    # DLPack shares immutable JAX input buffers. All writes use CuPy output.
    c, y = cp.from_dlpack(coeff), cp.from_dlpack(initial)
    steps, batch = c.shape[:2]
    assert c.shape == (steps, batch, 6, 26, 103) and y.shape == (batch, 103)
    assert c.dtype == y.dtype == cp.float64 and c.flags.c_contiguous and y.flags.c_contiguous
    kernel = cp.RawKernel(source(tab), "advance", options=("--std=c++17",))
    dest = cp.empty((steps, batch, 9, 103), dtype=cp.float64)
    stream = cp.cuda.get_current_stream()
    args = (y, dest, np.float64(dt), np.float64(dt * tab.a_diagonal[1]))

    if fields is not None:
        raw = cp.from_dlpack(fields)
        assert raw.shape == (steps, batch, 6, 11, 103) and raw.flags.c_contiguous
        assert raw.dtype == c.dtype
        direct = cp.RawKernel(source(tab, local=True), "advance", options=("--std=c++17",))
        invalid_local = cp.zeros(1, dtype=cp.int32)

    def execute(split, data=c, *, local=False):
        launch = direct if local else kernel
        extra = (invalid_local,) if local else ()
        stream.synchronize()
        start = time.perf_counter()
        stride = 1 if split else steps
        for first in range(0, steps, stride):
            launch((batch,), (128,), (data, *args, np.int32(first), np.int32(stride), *extra))
        stream.synchronize()
        return time.perf_counter()-start

    first = execute(False)
    reference = dest.copy()
    split_first = execute(True)
    if not bool(cp.array_equal(reference, dest)):
        raise ArithmeticError("One-launch and split CUDA replay disagree")

    def check_local():
        if int(invalid_local[0]):
            raise ArithmeticError("Invalid local elimination, coupling or pivot")

    if fields is not None:
        direct_first = execute(False, raw, local=True)
        check_local()
        direct_reference = dest.copy()
        execute(True, raw, local=True)
        check_local()
        if not bool(cp.array_equal(direct_reference, dest)):
            raise ArithmeticError("One-launch and split local solves disagree")

    def pipeline(local=False):
        # Regenerate the physical coefficients and factors every time.
        data, invalid = jax.block_until_ready(controls["fields" if local else "prepare"]())
        if np.any(invalid):
            raise ArithmeticError("Invalid trajectory input")
        execute(False, cp.from_dlpack(data), local=local)
        if local:
            check_local()

    def control(key):
        start = time.perf_counter()
        if key == "local":
            return execute(False, raw, local=True)
        if key in ("pipeline", "local_pipeline"):
            pipeline(local=key == "local_pipeline")
        else:
            jax.block_until_ready(controls[key]())
        return time.perf_counter()-start

    # Keep the card busy before collecting samples. Interleave both CUDA
    # calls with the JAX methods, reversing order after each repetition.
    start = time.perf_counter()
    warm_pairs = 0
    while time.perf_counter() - start < 2.:
        execute(False)
        execute(True)
        if fields is not None:
            execute(False, raw, local=True)
        warm_pairs += 1
    pipeline()
    if not bool(cp.array_equal(reference, dest)):
        raise ArithmeticError("Regenerating the input changed the CUDA result")
    names = (*controls, "pipeline")
    if fields is not None:
        pipeline(local=True)
        if not bool(cp.array_equal(direct_reference, dest)):
            raise ArithmeticError("Regenerating fields changed the local result")
        names += ("local", "local_pipeline")
    samples = {key: [] for key in (*names, "fused", "split")}
    for i in range(12):
        if i % 2 == 0:
            for key in names:
                samples[key].append(control(key))
        for split in ((False, True) if i % 2 else (True, False)):
            samples["split" if split else "fused"].append(execute(split))
        if i % 2:
            for key in reversed(names):
                samples[key].append(control(key))
    report = dict(cupy=cp.__version__, first_s=first, split_first_s=split_first, warm_s=samples,
                  warmup_pairs=warm_pairs, median_s={k: float(np.median(v)) for k, v in samples.items()},
                  registers=kernel.num_regs, local_bytes=kernel.local_size_bytes,
                  shared_bytes=kernel.shared_size_bytes)
    if fields is not None:
        check_local()
        report["local_kernel"] = dict(first_s=direct_first, registers=direct.num_regs,
                                      local_bytes=direct.local_size_bytes,
                                      shared_bytes=direct.shared_size_bytes)
        return cp.asnumpy(reference), cp.asnumpy(direct_reference), report
    return cp.asnumpy(reference), None, report
