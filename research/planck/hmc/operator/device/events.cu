// Keep the branches of the physical RHS fixed on each open interval.
// For LCDM the boundaries are ordered by k*tau thresholds of 30, 31,
// and at least 240. The discrete RSA crossing keeps its zero derivative.
struct Events {
    double t[5];
    double tangent[NC][5];

    __device__ inline int region(double x) const {
        return (x >= t[1]) + (x >= t[2]) + (x >= t[3]);
    }
};

__device__ __forceinline__ void fluid_boundary(
    Events& events, const BackgroundInput& bg, int index
) {
    const double* tau = bg.knots+TAU;
    const double target = (index == 1 ? UFA_TRIGGER : EFA_TRIGGER)/bg.k;
    // The time table includes three guard knots on each side.
    int lo=3, hi=3+20*RATE;
    if (target >= tau[hi*STRIDE]) {
        events.t[index] = 0.;
        for (int c=1;c<NC;++c) events.tangent[c][index]=0.;
        return;
    }
    while (hi-lo>1) {
        int middle = (hi+lo)>>1;
        if (tau[middle*STRIDE] <= target) lo=middle;
        else hi=middle;
    }
    const double* p = bg.knots+(lo-2)*STRIDE;
    double x = (target-tau[lo*STRIDE])/(tau[(lo+1)*STRIDE]-tau[lo*STRIDE]);
    // Locate the true threshold of the interpolated table, not the
    // approximating line. Retain the derivative of the implicit root.
    #pragma unroll
    for (int j=0;j<2;++j) {
        x += (target-interpolate(p,TAU,x))/slope(p,TAU,x);
        x = fmin(1.,fmax(0.,x));
    }
    events.t[index] = (lo-3+x)/RATE-20.;
    if (NC>1) {
        const double inv = -1./(RATE*slope(p,TAU,x));
        for (int c=1;c<NC;++c)
            events.tangent[c][index] = inv*interpolate(p+c*bg.column_stride, TAU, x);
    }
}

__device__ __forceinline__ void find_events(
    Events& events, const BackgroundInput& bg, double start, int* error
) {
    int i=threadIdx.x;
    if (i==0) {
        events.t[0]=start;
        events.t[3]=fmin(bg.cut,0.);
        events.t[4]=0.;
        for (int c=1;c<NC;++c) {
            events.tangent[c][0]=bg.dstart[c];
            events.tangent[c][3]=0.;
            events.tangent[c][4]=0.;
        }
    }
    if (i==1 || i==2) fluid_boundary(events,bg,i);
    __syncthreads();
    if (i==0 && !(start < events.t[1] && events.t[1] <= events.t[2]
            && events.t[2] <= events.t[3] && events.t[3] <= 0.)) *error=9;
    __syncthreads();
}

// Keep accepted mesh fractions within a segment fixed for the JVP.
// Changes of the segment endpoints propagate through the stage times,
// step length and dense output, including the motion of each saved time.
__device__ __forceinline__ void transport(
    const Events& events, BackgroundInput& bg, double t, double dt
) {
    const int j=events.region(t);
    bg.region=j;
    if (NC>1) {
        const double inv=1./(events.t[j+1]-events.t[j]);
        for (int c=1;c<NC;++c) {
            const double left=events.tangent[c][j];
            const double rate=(events.tangent[c][j+1]-left)*inv;
            bg.shift[c]=left+(t-events.t[j])*rate;
            bg.step[c]=dt*rate;
        }
    }
}
