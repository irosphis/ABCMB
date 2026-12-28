// Early scalar operator only. The caller has checked that the frozen block
// vanishes. All 128 threads participate, including 25 identity padding rows.

// Eight lanes own the columns of [I - V W | I]. Pivot on the left half,
// applying each row operation to both halves. Return the inverse row-major.
__device__ __forceinline__ void core_inverse(double* work, int* invalid) {
    const int c = threadIdx.x;
    if (c < 8) {
        double col[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            double val = (r == (c & 3)) ? 1. : 0.;
            if (c < 4) {
                const double* p = work + 4*(4*r+c);
                val -= (p[0]+p[1]) + (p[2]+p[3]);
            }
            col[r] = val;
        }
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            // All eight lanes select the same row. Keep the column in
            // registers, including on a row exchange.
            double size = fabs(__shfl_sync(0xff, col[k], k));
            #pragma unroll
            for (int r = k+1; r < 4; ++r) {
                double candidate = fabs(__shfl_sync(0xff, col[r], k));
                if (candidate > size) {
                    double tmp = col[k];
                    col[k] = col[r];
                    col[r] = tmp;
                    size = candidate;
                }
            }
            double pivot = __shfl_sync(0xff, col[k], k);
            if (!isfinite(pivot) || pivot == 0.) atomicExch(invalid, 1);
            col[k] /= pivot;
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                if (r != k) col[r] -= __shfl_sync(0xff, col[r], k)*col[k];
            }
        }
        // Reuse the first sixteen entries only after loading all columns.
        __syncwarp(0xff);
        if (c >= 4) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) work[4*r+c-4] = col[r];
        }
    }
    __syncthreads();
}

__device__ __noinline__ void factor_node(
    const double* src, double scale, double* a, double* work, int* invalid
) {
    const int i = threadIdx.x;
    __syncthreads();
    double row[7];
    #pragma unroll
    for (int j = 0; j < 11; ++j) {
        double x = entry(src, j, i);
        if (i < N) a[j*N+i] = x;
        if (j < 3) row[j] = (j == 1 ? 1. : 0.) - scale*x;
        else if (j < 7) row[j] = scale*x;
    }
    // Reduce the tridiagonal part and four columns of scale*U together.
    bool bad = row[1] <= 0. || !isfinite(row[1]);
    #pragma unroll
    for (int level = 0; level < 5; ++level) {
        int d = 1 << level;
        #pragma unroll
        for (int j = 0; j < 7; ++j) work[j*WIDTH+i] = row[j];
        __syncthreads();
        int lo = i >= d ? i-d : i;
        int hi = i+d < N ? i+d : i;
        double l = -row[0]/work[WIDTH+lo];
        double h = -row[2]/work[WIDTH+hi];
        bad |= (lo == i && l != 0.) || (hi == i && h != 0.);
        if (i < N) {
            a[(11+2*level)*N+i] = l;
            a[(12+2*level)*N+i] = h;
        }
        row[0] = l*work[lo];
        row[1] += l*work[2*WIDTH+lo] + h*work[hi];
        row[2] = h*work[2*WIDTH+hi];
        bad |= row[1] <= 0. || !isfinite(row[1]);
        #pragma unroll
        for (int j = 3; j < 7; ++j)
            row[j] += l*work[j*WIDTH+lo] + h*work[j*WIDTH+hi];
        __syncthreads();
    }
    if (bad || row[0] != 0. || row[2] != 0.) atomicExch(invalid, 1);
    double inv = 1./row[1];
    if (i < N) a[21*N+i] = inv;
    #pragma unroll
    for (int j = 3; j < 7; ++j) row[j] *= inv;

    // W = (I - scale*D)^(-1) scale*U. Accumulate V W across the four warps.
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        double v = entry(a, 7+r, i);
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            double partial = v*row[3+c];
            #pragma unroll
            for (int d = 16; d; d >>= 1)
                partial += __shfl_down_sync(0xffffffff, partial, d);
            if ((i & 31) == 0) work[4*(4*r+c)+(i >> 5)] = partial;
        }
    }
    __syncthreads();
    core_inverse(work, invalid);
    if (i < N) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            double value = 0.;
            #pragma unroll
            for (int j = 0; j < 4; ++j) value += row[3+j]*work[4*j+c];
            if (!isfinite(value)) atomicExch(invalid, 1);
            a[(22+c)*N+i] = value;
        }
    }
    __syncthreads();
}
