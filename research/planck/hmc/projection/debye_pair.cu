// Two adjacent orders share the same local coordinate. Evaluate only the
// oscillatory part, with the native transition tests and JVP outside.
template <class Real, int Degree>
__device__ __forceinline__ Radial local_values(
    double x, const double* spec, const Real* samples
) {
    const int segment = int(x/PAIR_WIDTH);
    const double t = x*(2./PAIR_WIDTH)-(2*segment+1);
    const double* start = samples+(2*(Degree+1))*segment;
    double a = start[2*Degree], j1 = start[2*Degree+1];
    #pragma unroll
    for (int n=Degree-1; n>=0; --n) {
        a = a*t+start[2*n];
        j1 = j1*t+start[2*n+1];
    }
    const double ell = spec[0];
    const double b = ell/x*a-j1;
    const double c = ((3.*ell*(ell-1.)-2.*x*x)*a+6.*x*j1)/2./(x*x);
    return {a,b,c,spec[1]*a/(x*x)};
}
