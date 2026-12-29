// Two adjacent orders share the same local coordinate. Evaluate only the
// oscillatory part, with the native transition tests and JVP outside.
template <class Real, int Degree>
__device__ __forceinline__ Radial local_values(
    double x, const double* spec, const Real* samples
#ifdef PAIR_INVERSE
    , double inv
#endif
) {
    const int segment = int(x/PAIR_WIDTH);
    const double t = x*(2./PAIR_WIDTH)-(2*segment+1);
#ifdef PAIR_TILE
    // One aligned 16-byte vector per degree. At similar distances,
    // adjacent k lanes typically touch nearby segments.
    const int tile = segment / PAIR_TILE;
    const int offset = tile*(Degree+1)*PAIR_TILE + segment%PAIR_TILE;
    double a = 0., j1 = 0.;
    #pragma unroll
    for (int n=Degree; n>=0; --n) {
        const int index = offset + n*PAIR_TILE;
#if defined(__CUDA_ARCH__)
        const double2 c = __ldg(reinterpret_cast<const double2*>(samples)+index);
        const double c0 = c.x, c1 = c.y;
#else
        const double c0 = samples[2*index], c1 = samples[2*index+1];
#endif
        a = n == Degree ? c0 : a*t+c0;
        j1 = n == Degree ? c1 : j1*t+c1;
    }
#else
    const double* start = samples+(2*(Degree+1))*segment;
    double a = start[2*Degree], j1 = start[2*Degree+1];
    #pragma unroll
    for (int n=Degree-1; n>=0; --n) {
        a = a*t+start[2*n];
        j1 = j1*t+start[2*n+1];
    }
#endif
    const double ell = spec[0];
#ifdef PAIR_INVERSE
    // One wave reciprocal per thread and one distance reciprocal per
    // source time, shared by the multipoles. Keep the phase k*chi in FP64.
    const double inv2 = inv*inv;
    const double b = (ell*inv)*a-j1;
    const double c = (1.5*ell*(ell-1.)*inv2-1.)*a+(3.*inv)*j1;
    return {a,b,c,(spec[1]*inv2)*a};
#else
    const double b = ell/x*a-j1;
    const double c = ((3.*ell*(ell-1.)-2.*x*x)*a+6.*x*j1)/2./(x*x);
    return {a,b,c,spec[1]*a/(x*x)};
#endif
}
