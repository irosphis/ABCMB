// One warp reads adjacent angles from a common Wigner row. Every lane
// accumulates all four correlations from a small multipole interval.
__device__ __forceinline__ void piece(
    const double* __restrict__ d, const double* __restrict__ m,
    const double* __restrict__ spectra, const double* __restrict__ angles,
    double* __restrict__ out, int start, int end, int nl, int width, int lane
) {
    const int stride = nl*width;
    // Angle coefficients remain fixed throughout the inner loop.
    const double s=angles[lane], g=angles[width+lane], gg=angles[2*width+lane];
    const double e=angles[3*width+lane], gg1=angles[4*width+lane];
    const double e2=angles[5*width+lane], gg2=angles[6*width+lane];
    const double g73=angles[7*width+lane], gg3=angles[8*width+lane];
    const double g43=angles[9*width+lane], g103=angles[10*width+lane];
    const double gg5=angles[11*width+lane], g23=angles[12*width+lane];
    const double g53=angles[13*width+lane];
    double xi=0., plus=0., minus=0., cross=0.;
    #pragma unroll 1
    for (int i=start;i<end;++i) {
        const double* q = d+i*width+lane;
        const double* z = m+12*i;
        const double atten = exp(-z[0]*s);
        const double common = e2+z[3]*gg2;
        const double conv = z[5]*gg3, uu=z[2]*gg1;
        const double t = q[0]*(1.+z[1]*gg)+q[2*stride]*(z[0]*g)+q[4*stride]*uu;
        const double p = q[3*stride]*common+q[6*stride]*(z[4]*g73)+q[9*stride]*conv;
        const double n = q[4*stride]*common+q[2*stride]*(z[6]*g43)+q[8*stride]*(z[7]*g103)
                       + 0.5*q[0]*uu+q[11*stride]*(z[8]*gg5);
        const double x = q[5*stride]*(e+z[11]*gg1)+q[stride]*(z[9]*g23)
                       + q[7*stride]*(z[10]*g53)+0.5*q[10*stride]*conv;
        const double pol = spectra[2*nl+i]*atten;
        xi += (spectra[i]*atten)*t;
        plus += pol*p;
        minus += pol*n;
        cross += (spectra[nl+i]*atten)*x;
    }
    out[lane]=xi;
    out[width+lane]=plus;
    out[2*width+lane]=minus;
    out[3*width+lane]=cross;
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
    piece(table+tile*12*nl*width, multipoles, powers, angles+tile*14*width,
          partials+(tile*gridDim.x+blockIdx.x)*4*width,
          start,end,nl,width,lane);
}
#endif
