// Propagate u=x*j_l from the closest half-integer in the oscillating
// region. The double-precision argument is centered before a possible
// cast. No interpolation across a change in the native radial formula.
template <class Real, int Degree>
__device__ __forceinline__ Radial local_values(
    double x, const double* spec, const Real* samples
) {
    const int m = int(2.*x+.5);
    const Real h = Real(x-.5*m), ell = Real(spec[0]);
    const Real L = ell*(ell+Real(1));
    const Real inv = Real(2)/Real(m), square = inv*inv;
    Real a[Degree+1];
    a[0]=samples[2*m];
    a[1]=samples[2*m+1];
    // (x0+h)^2 u'' + ((x0+h)^2 - l(l+1)) u = 0.
    #pragma unroll
    for (int n=0; n<Degree-1; ++n) {
        Real v = (square*(L-Real(n*(n-1)))-Real(1))*a[n]
                 -Real(2*n*(n+1))*inv*a[n+1];
        if (n>=1) v-=Real(2)*inv*a[n-1];
        if (n>=2) v-=square*a[n-2];
        a[n+2]=v*(Real(1)/Real((n+1)*(n+2)));
    }
    Real value=a[Degree], deriv=Real(0);
    #pragma unroll
    for (int n=Degree-1; n>=0; --n) {
        deriv=deriv*h+value;
        value=value*h+a[n];
    }
    const Real r=Real(1)/Real(x), rr=r*r;
    const Real j=value*r, dj=(deriv-j)*r;
    const Real quad=(Real(1.5)*L*rr-Real(1))*j-Real(3)*dj*r;
    return {j,dj,quad,Real(spec[1])*j*rr};
}
