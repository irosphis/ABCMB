// All abscissas are fixed. Only the density and the moving log query
// contribute tangents to the interpolation.
__device__ __forceinline__ double cubic(
    const double* v, double width, double t, double& derivative
) {
    const double delta=v[2]-v[0], m=width*v[1], n=width*v[3];
    const double a=3.*delta-2.*m-n, b=m+n-2.*delta;
    derivative=(m+t*(2.*a+3.*b*t))/width;
    return v[0]+t*(m+t*(a+t*b));
}

// Each lane advances one ell through a short group of consecutive times.
// Skip the logarithmic matter tail completely inside the CMB wave grid.
__device__ __forceinline__ void integrate(
    const double* __restrict__ x, const double* __restrict__ ell,
    const double* __restrict__ nodes, const double* __restrict__ fields,
    const double* __restrict__ spline, const double* __restrict__ high,
    double* __restrict__ out, int lo, int hi, int nt, int nx, int nh, int nl, int l
) {
    const double lam=ell[2*l], log_l=ell[2*l+1];
    const double low=nodes[0], log_low=nodes[1], top=nodes[2], log_top=nodes[3];
    const double idx=(nx-1)/(x[nx-1]-x[0]);
    const double* grid=nodes+2;
    // The first ROWS contractions are the potential and its dynamical
    // columns. The final contraction is the distance moment for n_s.
    double sums[ROWS+1]={};
    int last=0;
    for (int i=lo;i<hi;++i) {
        const double* f=fields+3*i;
        const double k=lam/f[0], log_chi=f[1], w=f[2], q=log_l-log_chi;
        double y, dy[ROWS];
        if (k <= top) {
            const double qc=q<log_low ? log_low : q>log_top ? log_top : q;
            const int guess=int((qc-x[0])*idx);
            const int j=guess<0 ? 0 : guess>nx-2 ? nx-2 : guess;
            const double width=x[j+1]-x[j], t=(qc-x[j])/width;
            const double* v=spline+2*(i*nx+j);
            double slope;
            const double interp=cubic(v,width,t,slope);
            // Match clip's symmetric JAX derivative at each exact boundary.
            const double clip_grad=(q<log_low || q>log_top) ? 0. :
                                   (q==log_low || q==log_top) ? .5 : 1.;
            const double ratio=k<low ? low/k : 1.;
            const double adjust=k<low ? 2. : (k==low || k==top) ? 1. : 0.;
            y=interp*ratio*ratio;
            #pragma unroll
            for (int d=1;d<ROWS;++d) {
                double unused;
                const double z=cubic(v+2*d*nt*nx,width,t,unused);
                const double dc=f[3*d*nt+1];
                dy[d]=(z+(adjust*interp-clip_grad*slope)*dc)*ratio*ratio;
            }
        } else {
            // Adjacent times use the previous segment as a cursor.
            // The second loop also supports decreasing test segments.
            while (last<nh-2 && q>=grid[2*(last+1)+1]) ++last;
            while (last>0 && q<grid[2*last+1]) --last;
            const double left=grid[2*last+1], right=grid[2*(last+1)+1];
            const bool below=q<left, above=q>right;
            const double u=below ? 0. : above ? 1. : (q-left)/(right-left);
            const double* h=high+i*nh+last;
            const double log_y=below ? h[0] : above ? h[1] : h[0]+u*(h[1]-h[0]);
            const double slope=below || above ? 0. : (h[1]-h[0])/(right-left);
            y=exp(log_y-2.*q);
            #pragma unroll
            for (int d=1;d<ROWS;++d) {
                const double* dh=h+d*nt*nh;
                const double dr=dh[0]+u*(dh[1]-dh[0]);
                dy[d]=y*(dr+(2.-slope)*f[3*d*nt+1]);
            }
        }
        const double term=w*y*y;
        sums[0]+=term;
        sums[ROWS]+=term*log_chi;
        #pragma unroll
        for (int d=1;d<ROWS;++d)
            sums[d]+=f[3*d*nt+2]*y*y+2.*w*y*dy[d];
    }
    #pragma unroll
    for (int d=0;d<=ROWS;++d) out[d*nl+l]=sums[d];
}

#ifndef HOST_CHECK
extern "C" __global__ void limber_sweep(
    const double* __restrict__ x, const double* __restrict__ ell,
    const double* __restrict__ nodes, const double* __restrict__ fields,
    const double* __restrict__ spline, const double* __restrict__ high,
    double* __restrict__ out, int nt, int nx, int nh, int nl
) {
    const int b=blockIdx.z, l=blockIdx.x*blockDim.x+threadIdx.x;
    if (l>=nl) return;
    const int offset=b*ROWS*nt, lo=blockIdx.y*SPAN;
    const int hi=lo+SPAN<nt ? lo+SPAN : nt;
    integrate(x,ell,nodes+2*b*(nh+1),fields+3*offset,spline+2*offset*nx,high+offset*nh,
              out+(b*gridDim.y+blockIdx.y)*(ROWS+1)*nl,lo,hi,nt,nx,nh,nl,l);
}
#endif
