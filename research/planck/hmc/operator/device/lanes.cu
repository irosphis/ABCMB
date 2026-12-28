// Each tridiagonal chain must fit in one warp. Keep all persistent arrays
// in physical order. Padding lanes own unique scratch rows [103,128).
__device__ __forceinline__ int physical_row() {
    const int t = threadIdx.x, lane = t & 31;
    if (t < 32) return lane < 18 ? MASS+lane : lane < 31 ? PHOTON+lane-18 : 0;
    if (t < 64) return lane < 18 ? MASS+BIN+lane : lane < 29 ? POL+lane-18 : FLUID+lane-29;
    if (t < 96) return lane < 18 ? MASS+2*BIN+lane : lane < 21 ? CDM+lane-18 : 103+lane-21;
    return lane < 18 ? RAD+lane : 114+lane-18;
}

// The union of the support of the four feedback rows, including all
// possible RSA terms. In a warp, lane j visits the jth occupied column.
__device__ __forceinline__ int feedback_row(int j) {
    return j < 7 ? j : j == 7 ? POL : j == 8 ? POL+2 : j < 11 ? RAD+j-9 :
           j < 17 ? MASS+((j-11)>>1)*BIN+((j-11)&1) : FLUID+j-17;
}

__device__ __forceinline__ double sum_warp(double x) {
    #pragma unroll
    for (int d = 16; d; d >>= 1) x += __shfl_down_sync(0xffffffff, x, d);
    return x;
}

// The caller has already written the physical vector and synchronized.
// Distribute the four contractions across the four warps in the block.
__device__ __forceinline__ double sparse_coupled(
    const double* a, int offset, double* state, const double* lead=nullptr,
    const double* correction=nullptr
) {
    const int t = threadIdx.x, i = physical_row(), lane = t & 31, c = t >> 5;
    const int j = feedback_row(lane);
    double f = lane < 19 ? (lead ? lead[c*19+lane] : a[(7+c)*N+j])*state[j] : 0.;
    f = sum_warp(f);
    if (lane == 0) state[WIDTH+c] = f;
    __syncthreads();
    double y = 0.;
    #pragma unroll
    for (int r = 0; r < 4; ++r)
        y += (correction ? correction[r] : entry(a,offset+r,i))*state[WIDTH+r];
    __syncthreads();
    return y;
}

__device__ __forceinline__ double sparse_derivative(
    const double* a, const double* du, const double* dv, double* state
) {
    const int t = threadIdx.x, i = physical_row(), lane = t & 31, c = t >> 5;
    double* deriv = state+WIDTH;
    double* vectors = deriv+WIDTH;
    double* parts = vectors+4*N;
    if (i < N) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) vectors[r*N+i] = dv[r];
    }
    __syncthreads();
    double f = 0., df = 0.;
    if (lane < 19) {
        const int j = feedback_row(lane);
        double v = a[(7+c)*N+j];
        f = v*state[j];
        df = vectors[c*N+j]*state[j]+v*deriv[j];
    }
    f = sum_warp(f);
    df = sum_warp(df);
    if (lane == 0) {
        parts[c] = f;
        parts[4+c] = df;
    }
    __syncthreads();
    double y = 0.;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        y += du[r]*parts[r];
        y += entry(a,3+r,i)*parts[4+r];
    }
    __syncthreads();
    return y;
}

// A given row reads only its own PCR multipliers and final correction.
// The tridiagonal response used to form the central 4x4 system remains shared.
struct WarpFactors {
    PcrFactor lower[5], upper[5], inv;
    double correction[4];
};

#if REGISTER_FACTORS
#define FACTOR_INLINE __forceinline__
#else
#define FACTOR_INLINE __noinline__
#endif

__device__ FACTOR_INLINE void warp_factor(
    double scale, double* a, double* work, int* invalid, WarpFactors* local=nullptr
) {
    const int t = threadIdx.x, i = physical_row(), lane = t & 31;
    PcrFactor lo = -scale*entry(a,0,i), mid = 1.-scale*entry(a,1,i), hi = -scale*entry(a,2,i);
    PcrFactor u[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) u[j] = scale*entry(a,3+j,i);
    bool bad = mid <= 0. || !isfinite(mid);
    #pragma unroll
    for (int level = 0; level < 5; ++level) {
        const int d = 1 << level;
        PcrFactor inv = PcrFactor(1)/mid;
        PcrFactor l = -lo*__shfl_up_sync(0xffffffff, inv, d);
        PcrFactor h = -hi*__shfl_down_sync(0xffffffff, inv, d);
        if (REGISTER_FACTORS) {
            local->lower[level] = l;
            local->upper[level] = h;
        } else if (i < N) {
            a[(11+2*level)*N+i] = l;
            a[(12+2*level)*N+i] = h;
        }
        bad |= (lane < d && l != 0.) || (lane+d >= 32 && h != 0.);
        mid += l*__shfl_up_sync(0xffffffff, hi, d) + h*__shfl_down_sync(0xffffffff, lo, d);
        lo = l*__shfl_up_sync(0xffffffff, lo, d);
        hi = h*__shfl_down_sync(0xffffffff, hi, d);
        bad |= mid <= 0. || !isfinite(mid);
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            u[j] += l*__shfl_up_sync(0xffffffff, u[j], d)
                    + h*__shfl_down_sync(0xffffffff, u[j], d);
    }
    if (bad || lo != 0. || hi != 0.) atomicExch(invalid, 1);
    PcrFactor inv = PcrFactor(1)/mid;
    if (REGISTER_FACTORS) local->inv = i < N ? inv : 0.;
    if (i < N) {
        if (!REGISTER_FACTORS) a[21*N+i] = inv;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            u[c] *= inv;
            work[64+c*N+i] = u[c];
        }
    }
    __syncthreads();
    // Each warp owns one column. The first 64 slots retain the interface
    // of the pivoted 4x4 core shared with the reference implementation.
    const int c = t >> 5, j = feedback_row(lane);
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        double f = lane < 19 ? a[(7+r)*N+j]*work[64+c*N+j] : 0.;
        f = sum_warp(f);
        if (lane < 4) work[4*(4*r+c)+lane] = lane ? 0. : f;
    }
    __syncthreads();
    core_inverse(work, invalid);
    if (REGISTER_FACTORS || i < N) {
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            double entry = 0.;
            #pragma unroll
            for (int r = 0; r < 4; ++r) entry += u[r]*work[4*r+q];
            if (!isfinite(entry)) atomicExch(invalid, 1);
            if (REGISTER_FACTORS) local->correction[q] = i < N ? entry : 0.;
            else a[(22+q)*N+i] = entry;
        }
    }
    __syncthreads();
}

__device__ __forceinline__ double warp_solve(
    const double* a, double rhs, double* state, const WarpFactors& local,
    const double* lead=nullptr
) {
    const int i = physical_row();
    PcrRhs x = rhs;
    #pragma unroll
    for (int level = 0; level < 5; ++level) {
        const int d = 1 << level;
        PcrRhs l = __shfl_up_sync(0xffffffff, x, d);
        PcrRhs h = __shfl_down_sync(0xffffffff, x, d);
        PcrRhs lower = REGISTER_FACTORS ? local.lower[level] : entry(a,11+2*level,i);
        PcrRhs upper = REGISTER_FACTORS ? local.upper[level] : entry(a,12+2*level,i);
        x += lower*l;
        x += upper*h;
    }
    PcrRhs inv = REGISTER_FACTORS ? local.inv : entry(a,21,i);
    x *= inv;
    state[i] = x;
    __syncthreads();
    return x+sparse_coupled(a,22,state,lead,REGISTER_FACTORS ? local.correction : nullptr);
}
