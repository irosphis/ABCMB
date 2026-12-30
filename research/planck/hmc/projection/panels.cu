// Two independent polynomial chains per adjacent order. One 16-byte word
// holds a pair of double coefficients or two pairs of float coefficients.
template <class Real, int Degree>
__device__ __forceinline__ Radial local_values(
    double x, const double* spec, const Real* samples, double inv
) {
    static_assert(Degree % 2 == 1 && (PANEL_LEAD == 4 || PANEL_LEAD == 6));
    const int segment = int(x/PAIR_WIDTH);
    const double t = x*(2./PAIR_WIDTH)-(2*segment+1);
    const Real* row = samples + 2*segment*PANEL_PAIRS;
    double a = 0., b = 0.;
    #pragma unroll
    for (int n = PANEL_LEAD-1; n >= 0; --n) {
#ifdef __CUDA_ARCH__
        const double2 pair = __ldg(reinterpret_cast<const double2*>(row)+n);
        const double u = pair.x, v = pair.y;
#elif defined(PANEL_COMPACT)
        double u, v;
        __builtin_memcpy(&u,row+2*n,sizeof(double));
        __builtin_memcpy(&v,row+2*n+1,sizeof(double));
#else
        const double u = row[2*n], v = row[2*n+1];
#endif
        a = a*t+u;
        b = b*t+v;
    }
#ifdef PANEL_COMPACT
    const float h = float(t);
    float r = 0.f, s = 0.f;
    #pragma unroll
    for (int n = PANEL_PAIRS-1; n >= PANEL_LEAD; --n) {
#ifdef __CUDA_ARCH__
        const float4 p = __ldg(reinterpret_cast<const float4*>(row)+n);
        const float u0=p.x, v0=p.y, u1=p.z, v1=p.w;
#else
        float p[4];
        __builtin_memcpy(p,row+2*n,4*sizeof(float));
        const float u0=p[0], v0=p[1], u1=p[2], v1=p[3];
#endif
        r = (r*h+u1)*h+u0;
        s = (s*h+v1)*h+v0;
    }
#else
    double r = 0., s = 0.;
    #pragma unroll
    for (int n = Degree; n >= PANEL_LEAD; --n) {
#ifdef __CUDA_ARCH__
        const double2 p = __ldg(reinterpret_cast<const double2*>(row)+n);
        const double u = p.x, v = p.y;
#else
        const double u = row[2*n], v = row[2*n+1];
#endif
        r = r*t+u;
        s = s*t+v;
    }
#endif
    const double t2 = t*t, t4 = t2*t2;
    const double power = PANEL_LEAD == 6 ? t4*t2 : t4;
    a += power*double(r);
    b += power*double(s);
    const double ell = spec[0], square = inv*inv;
    const double t1 = (ell*inv)*a-b;
    const double t2phi = (1.5*ell*(ell-1.)*square-1.)*a + (3.*inv)*b;
    return {a,t1,t2phi,(spec[1]*square)*a};
}
