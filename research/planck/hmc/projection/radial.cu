// Native ABCMB radial prescription. Also compiled as ordinary C++ in the
// independent value and tangent tests. The argument is always FP64.
struct Radial {
    double t0, t1, t2, e;
};

__device__ __forceinline__ double debye(double ell, double x) {
    // DLMF 10.19.6 with the same truncation as abcmb.utils.bessel.j.
    constexpr double pi = 3.1415926535897932384626433832795;
    const double nu = ell+0.5, n2 = nu*nu;
    double s = sqrt(x*x-n2);
    double c = nu/s, q = c*c;
    double xi = s - nu*(pi/2.) + nu*asin(nu/x) - pi/4.;
    double even = 1. - q*(81.+q*(462.+385.*q))/1152./n2;
    double odd = c*(3.+5.*q)/24./nu -
        c*q*(30375.+q*(369603.+q*(765765.+425425.*q)))/414720./(n2*nu);
    return sqrt(1./(x*s))*(cos(xi)*even+sin(xi)*odd);
}

__device__ __forceinline__ double tabulate(
    double x, double left, double right, const double* table, int n
) {
    if (x < left) return 0.;
    double pos = fmax(1.e-6,fmin((x-left)/(right-left)*(n-1),n-1.-1.e-6));
    int i = int(pos);
    double t = pos-i;
    double b = table[i], c = table[i+1];
    double a = i > 0 ? table[i-1] : b;
    double d = i+2 < n ? table[i+2] : c;
    return b+0.5*t*(c-a+t*(2.*a-5.*b+4.*c-d+t*(3.*(b-c)+d-a)));
}

__device__ __forceinline__ Radial values(
    double x, const double* spec, const double* table, int n
) {
    double ell = spec[0];
    double j0 = 0., j1 = 0.;
    bool high0 = x >= spec[3], high1 = x >= spec[5], high2 = x >= spec[7];
    if (high0 || high1 || high2) j0 = debye(ell, x);
    if (high1 || high2) j1 = debye(ell+1., x);
    double a = high0 ? j0 : tabulate(x, spec[2], spec[3], table, n);
    double b = high1 ? ell/x*j0-j1 : tabulate(x, spec[4], spec[5], table+n, n);
    double c = high2 ? ((3.*ell*(ell-1.)-2.*x*x)*j0+6.*x*j1)/2./(x*x)
                     : tabulate(x, spec[6], spec[7], table+2*n, n);
    return {a,b,c,spec[1]*a/(x*x)};
}

__device__ __forceinline__ Radial derivative_from_reciprocal(
    const Radial& phi, double inv, const double* spec
) {
    // This mirrors ABCMB's custom JVP, including the analytic identity
    // for the derivative of the quadrupole radial function.
    double ll = spec[0]*(spec[0]+1.);
    double j2 = (2.*phi.t2-phi.t0)/3.;
    double j3 = -2.*j2*inv + (2.+ll)*phi.t1*inv*inv - phi.t1 -
                2.*ll*phi.t0*inv*inv*inv;
    return {phi.t1, j2, (3.*j3+phi.t1)/2.,
            (spec[1]*phi.t1*inv-2.*phi.e)*inv};
}

__device__ __forceinline__ Radial derivative(
    const Radial& phi, double x, const double* spec
) {
    return derivative_from_reciprocal(phi,1./x,spec);
}

#ifndef LOCAL_DEGREE
#define LOCAL_DEGREE 0
#endif
#ifndef HOST_CHECK
// One thread integrates all times for one (k, ell, cosmology). Adjacent
// threads read consecutive k values and reuse the same radial limits.
extern "C" __global__ void radial(
    const double* __restrict__ fields,
    const double* __restrict__ distances,
    const double* __restrict__ waves,
    const double* __restrict__ specifications,
    const double* __restrict__ tables,
#if LOCAL_DEGREE
    const LocalReal* __restrict__ samples,
#endif
#ifdef BAND_HIGH
    const int* __restrict__ ends,
#endif
#ifdef SPIN_WINDOW
    const int* __restrict__ stops,
#endif
    double* __restrict__ transfers,
    int batch, int nk, int nt, int nl, int size
) {
    const int ik = blockIdx.x*blockDim.x + threadIdx.x;
    const int il = blockIdx.y, ib = blockIdx.z;
    if (ik >= nk) return;
    const double* spec = specifications + 8*il;
    const double* table = tables + 3*size*il;
    double low = fmin(spec[2],fmin(spec[4],spec[6]));
#if LOCAL_DEGREE
    const double high = fmax(spec[3],fmax(spec[5],spec[7]));
    const LocalReal* nodes = samples + il*LOCAL_KNOTS*2;
#ifdef PAIR_CROSSING
    const double start = fmin(spec[3],fmin(spec[5],spec[7]));
#endif
#endif
    double k = waves[ik];
    const int slab = nt*nk, row = nl*nk;
    double tt[COLS] = {}, ee[COLS] = {};
    int end = nt;
#ifdef BAND_HIGH
    // The band uses a constant reference distance only to select work.
    // The moving cosmology-dependent distances still set every Bessel phase.
    if (k*BAND_DISTANCE > spec[0]+BAND_HIGH) end = 0;
    else if (k >= BAND_LATE && ends[ib] < end) end = ends[ib];
#endif
#ifdef PAIR_INVERSE
    const double inv_k = 1./k;
    const double* inv_chi = distances + COLS*batch*nt;
#endif
#ifdef PAIR_PHASES
    // Descending distances visit the three regions in order. Resume
    // with the same time index at each crossing, retaining summation order.
    int t = 0;
#ifdef SPIN_WINDOW
    // The full table branch at the end must still see all source times.
    // Bound only the first part of the oscillatory branch by spin support.
    const int last = stops[ib*nk+ik];
    constexpr int phases = 4;
#else
    constexpr int phases = 3;
#endif
    #pragma unroll
    for (int phase = 0; phase < phases; ++phase) {
    const double bound = phase == 0 ? PAIR_LIMIT : (phase == phases-1 ? low : high);
#ifdef SPIN_WINDOW
    const int limit = phase == 1 && last < end ? last : end;
#else
    const int limit = end;
#endif
    for (; t < limit; ++t) {
#else
    for (int t = 0; t < end; ++t) {
#endif
        const int at = ib*nt+t;
        const double x = k*distances[at];
#ifdef PAIR_INVERSE
        const double inv = inv_k*inv_chi[at];
#ifdef PAIR_CROSSING
        if (x < low) break;
        // The three transition thresholds differ. A single pair of
        // adjacent-order values serves whichever channels have crossed.
        Radial r;
        if (x >= PAIR_LIMIT) {
            r = values(x,spec,table,size);
        } else {
            r = x >= start ? local_values<LocalReal, LOCAL_DEGREE>(x,spec,nodes,inv)
                           : Radial{0.,0.,0.,0.};
            if (x < high) {
                if (x < spec[3]) {
                    r.t0 = tabulate(x,spec[2],spec[3],table,size);
                    r.e = (spec[1]*(inv*inv))*r.t0;
                }
                if (x < spec[5]) r.t1 = tabulate(x,spec[4],spec[5],table+size,size);
                if (x < spec[7]) r.t2 = tabulate(x,spec[6],spec[7],table+2*size,size);
            }
        }
#else
#ifdef PAIR_PHASES
        if (x < bound) break;
        const bool oscillatory = phase > 0 && phase < phases-1;
#else
        if (x < low) break;
        const bool oscillatory = x >= high && x < PAIR_LIMIT;
#endif
        const Radial r = oscillatory
            ? local_values<LocalReal, LOCAL_DEGREE>(x,spec,nodes,inv)
            : values(x,spec,table,size);
#endif
#elif LOCAL_DEGREE
        if (x < low) break;  // This path requires decreasing distances.
#if PAIR_WIDTH
        const Radial r = x >= high && x < PAIR_LIMIT
#else
        const Radial r = x >= high && x <= .5*(LOCAL_KNOTS-1)
#endif
                       ? local_values<LocalReal, LOCAL_DEGREE>(x,spec,nodes)
                       : values(x,spec,table,size);
#else
        if (x < low) continue;
        const Radial r = values(x,spec,table,size);
#endif
        const double* q = fields+ib*4*slab+t*nk+ik;
#ifdef SPIN_WINDOW
        if (phase == 2) {
            // Only the temperature monopole and dipole have sources.
            // Their moving argument still contributes through the second
            // Bessel derivative. Keep t2 even with a zero quadrupole.
            tt[0] += q[0]*r.t0 + q[slab]*r.t1;
            if (COLS > 1) {
                const double j2 = (2.*r.t2-r.t0)/3.;
                const double dot_t = q[0]*r.t1 + q[slab]*j2;
                #pragma unroll
                for (int j = 1; j < COLS; ++j) {
                    const double dx = k*distances[j*batch*nt+at];
                    const double* dq = q + j*batch*4*slab;
                    tt[j] += dq[0]*r.t0 + dq[slab]*r.t1 + dx*dot_t;
                }
            }
            continue;
        }
#endif
        const double a = q[0], b = q[slab], c = q[2*slab], e = q[3*slab];
        tt[0] += a*r.t0 + b*r.t1 + c*r.t2;
        ee[0] += e*r.e;
        if (COLS > 1) {
#ifdef PAIR_INVERSE
            Radial d = derivative_from_reciprocal(r,inv,spec);
#else
            Radial d = derivative(r,x,spec);
#endif
            const double dot_t = a*d.t0 + b*d.t1 + c*d.t2;
            const double dot_e = e*d.e;
            #pragma unroll
            for (int j = 1; j < COLS; ++j) {
                double dx = k*distances[j*batch*nt+at];
                const double* dq = q + j*batch*4*slab;
                tt[j] += dq[0]*r.t0 + dq[slab]*r.t1 + dq[2*slab]*r.t2 + dx*dot_t;
                ee[j] += dq[3*slab]*r.e + dx*dot_e;
            }
        }
    }
#ifdef PAIR_PHASES
    }
#endif
    #pragma unroll
    for (int j = 0; j < COLS; ++j) {
        const int index = (j*batch+ib)*2*row+il*nk+ik;
        transfers[index] = tt[j];
        transfers[index+row] = ee[j];
    }
}
#endif
