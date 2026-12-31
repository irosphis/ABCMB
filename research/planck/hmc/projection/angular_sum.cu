// A single expression for all four correlations. Each angle coefficient
// has two partials in the joint build. Multipole weights and Wigner
// functions are constant. Only linear operations on these coefficients
// are needed inside the brackets.
#if COLUMNS == 1
#define ROWS 1
#define FACTORS 14
using Term = double;
__device__ __forceinline__ Term load(const double* a, int width, int j) {
    return a[width*j];
}
#else
#define ROWS (COLUMNS+2)
#define FACTORS 42
struct Term { double value, ds, dg; };
__device__ __forceinline__ Term operator+(Term a, Term b) {
    return {a.value+b.value, a.ds+b.ds, a.dg+b.dg};
}
__device__ __forceinline__ Term operator+(double a, Term b) {
    return {a+b.value, b.ds, b.dg};
}
__device__ __forceinline__ Term operator*(double a, Term b) {
    return {a*b.value, a*b.ds, a*b.dg};
}
__device__ __forceinline__ Term load(const double* a, int width, int j) {
    return {a[width*j], a[width*(14+j)], a[width*(28+j)]};
}
#endif

// One warp reads adjacent angles from a common Wigner row. Every lane
// accumulates all four correlations from a small multipole interval.
__device__ __forceinline__ void piece(
    const double* __restrict__ d, const double* __restrict__ m,
    const double* __restrict__ spectra, const double* __restrict__ angles,
    double* __restrict__ out, int start, int end, int nl, int width, int lane
) {
    const int stride = nl*width;
    const double* a = angles+lane;
    const double s=a[0];
    const auto g=load(a,width,1), gg=load(a,width,2);
    const auto gg1=load(a,width,4), gg2=load(a,width,6);
#if ATTENUATION == 3
    // Form the change to the unlensed power before summing over ell.
    // The factors multiplying shear or its square retain their full values.
    const double e=expm1(s), e2=expm1(2.*s), base=0.;
#else
    const auto e=load(a,width,3), e2=load(a,width,5);
    const double base=1.;
#endif
    const auto g73=load(a,width,7), gg3=load(a,width,8), g43=load(a,width,9);
    const auto g103=load(a,width,10), gg5=load(a,width,11);
    const auto g23=load(a,width,12), g53=load(a,width,13);
    double sum[ROWS][4] = {};
    // In the physical table ell=i+2 and m[12*i]=ell*(ell+1)/2.
    // Restart at the exact attenuation of each short contiguous span.
#if ATTENUATION == 1
    double atten = exp(-m[12*start]*s);
    double ratio = exp(-(start+3.)*s);
    const double step = exp(-s);
#elif ATTENUATION == 2 || ATTENUATION == 3
#if ATTENUATION == 3
    double change = expm1(-m[12*start]*s);
#else
    double atten = exp(-m[12*start]*s);
#endif
    double offset = expm1(-(start+3.)*s);
    const double step = expm1(-s);
#endif
    #pragma unroll 1
    for (int i=start;i<end;++i) {
        const double* q = d+i*width+lane;
        const double* z = m+12*i;
#if !ATTENUATION
        const double atten = exp(-z[0]*s);
#endif
        const auto common = e2+z[3]*gg2;
        const auto conv = z[5]*gg3, uu=z[2]*gg1;
        const auto t = q[0]*(base+z[1]*gg)+q[2*stride]*(z[0]*g)+q[4*stride]*uu;
        const auto p = q[3*stride]*common+q[6*stride]*(z[4]*g73)+q[9*stride]*conv;
        const auto n = q[4*stride]*common+q[2*stride]*(z[6]*g43)+q[8*stride]*(z[7]*g103)
                     + 0.5*q[0]*uu+q[11*stride]*(z[8]*gg5);
        const auto x = q[5*stride]*(e+z[11]*gg1)+q[stride]*(z[9]*g23)
                     + q[7*stride]*(z[10]*g53)+0.5*q[10*stride]*conv;
#if ATTENUATION == 3
        const double atten = 1.+change, pol = spectra[2*nl+i];
        sum[0][0] += spectra[i]*fma(atten,t,change*q[0]);
        sum[0][1] += pol*fma(atten,p,change*q[3*stride]);
        sum[0][2] += pol*fma(atten,n,change*q[4*stride]);
        sum[0][3] += spectra[nl+i]*fma(atten,x,change*q[5*stride]);
#elif COLUMNS == 1
        const double pol = spectra[2*nl+i]*atten;
        sum[0][0] += (spectra[i]*atten)*t;
        sum[0][1] += pol*p;
        sum[0][2] += pol*n;
        sum[0][3] += (spectra[nl+i]*atten)*x;
#else
        const Term b[4]={t,p,n,x};
        const int channel[4]={0,2,2,1};
        #pragma unroll
        for (int h=0;h<4;++h) {
            const double* src=spectra+channel[h]*nl+i;
            const double kernel=atten*b[h].value;
            // Linear dependence on the power. Apply the same kernel to
            // the primal and every source direction while it is live.
            #pragma unroll
            for (int j=0;j<COLUMNS;++j)
                sum[j][h] += src[3*j*nl]*kernel;
            // The derivative of the common attenuation enters only ds.
            const double w=src[0]*atten;
            sum[COLUMNS][h]   += w*(b[h].ds-z[0]*b[h].value);
            sum[COLUMNS+1][h] += w*b[h].dg;
        }
#endif
#if ATTENUATION == 1
        atten *= ratio;
        ratio *= step;
#elif ATTENUATION == 3
        change = fma(1.+change, offset, change);
        offset = fma(1.+offset, step, offset);
#elif ATTENUATION == 2
        // Store the small difference from unity until the fused update.
        atten = fma(atten, offset, atten);
        offset = fma(1.+offset, step, offset);
#endif
    }
    #pragma unroll
    for (int j=0;j<ROWS;++j) {
        #pragma unroll
        for (int h=0;h<4;++h)
            out[(4*j+h)*width+lane]=sum[j][h];
    }
}

#ifndef HOST_CHECK
extern "C" __global__ void angular_sum(
    const double* __restrict__ table, const double* __restrict__ multipoles,
    const double* __restrict__ powers, const double* __restrict__ angles,
    double* __restrict__ partials, int nl
) {
    const int lane=threadIdx.x, width=blockDim.x, tile=blockIdx.y;
    const int start=blockIdx.x*SPAN;
    const int end=start+SPAN<nl ? start+SPAN : nl;
    piece(table+tile*12*nl*width, multipoles, powers, angles+tile*FACTORS*width,
          partials+(tile*gridDim.x+blockIdx.x)*ROWS*4*width,
          start,end,nl,width,lane);
}
#endif
