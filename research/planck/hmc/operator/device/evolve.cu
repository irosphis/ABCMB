// One block per independent (cosmology, k). Derivative columns follow
// the accepted primal steps. No stage matrices escape the block.
struct BackgroundInput {
    const double* knots;
    int column_stride;
    double k, cut;
    double dstart[NC], shift[NC], step[NC];
    int region;
};

@EVENTS@
// A forward trial needs at most 64+4*N entries for the response
// matrix, or 2*WIDTH+4*N+8 to differentiate A(t)y in Rodas5P.
constexpr int SCRATCH = !REGISTER_FACTORS || NC>1 ? 7*WIDTH :
                        RODAS ? 2*WIDTH+4*N+8 : 64+4*N;
static_assert(SCRATCH >= 64+4*N, "Factor scratch is too small");
struct Work {
    double node[(REGISTER_FACTORS?11:26)*N];
    double scratch[SCRATCH];
    double coeff[(NC+RODAS)*STRIDE];
#if RODAS
    double leading[4*19];
    double left_node[NC>1?11*N:1],left_coeff[NC>1?NC*STRIDE:1];
#endif
#if PHASE_LIMIT
    double first_save, frequency;
#endif
    int invalid;
    Events events;
    int region;
};

__device__ __noinline__ void assemble(
    Work& w, const BackgroundInput& bg, double t, double t_weight, double scale
) {
    const int lane = threadIdx.x;
    __syncthreads();
    if (lane < STRIDE) {
        const int i = lane;
        // The table spans every allowed starting time and c > 1 trial.
        if (!(t >= -20. && t <= 0.01)) atomicExch(&w.invalid, 2);
        double u = (fmax(-20., fmin(t, 0.01))+20.)*RATE;
        int index = (int)u;
        double f = u-index;
        const double* knots = bg.knots+(index+1)*STRIDE;
        w.coeff[i] = interpolate(knots, i, f);
#if PHASE_LIMIT
        if (i==G && scale!=0.) w.frequency = bg.k*w.coeff[i];
#endif
#if RODAS
        if (scale!=0.) w.coeff[NC*STRIDE+i]=RATE*slope(knots,i,f);
#endif
        if (NC > 1) {
            double slope_t = (ALIGN_EVENTS ? RATE : t_weight*RATE)*slope(knots, i, f);
            #pragma unroll
            for (int col = 1; col < NC; ++col)
                w.coeff[col*STRIDE+i] = interpolate(knots+col*bg.column_stride, i, f)
                                        + slope_t*(ALIGN_EVENTS
                                            ? bg.shift[col]+t_weight*bg.step[col]
                                            : bg.dstart[col]);
        }
    }
    __syncthreads();
    const int i = WARP ? physical_row() : threadIdx.x;
    if (i < N) {
        double kt = bg.k*w.coeff[TAU];
        bool rsa = ALIGN_EVENTS ? bg.region >= 3 : t > bg.cut;
        bool ufa = ALIGN_EVENTS ? bg.region >= 1 : kt > UFA_TRIGGER;
        bool fluid = ALIGN_EVENTS ? bg.region >= 2 : kt > EFA_TRIGGER;
        Row<double> r = hierarchy(w.coeff, bg.k, i, rsa, ufa, fluid, false);
        if (rsa) substitute_radiation(r, w.coeff, bg.k*bg.k, i);
        double* a = w.node + i;
        a[0] = r.lower; a[N] = r.diag; a[2*N] = r.upper;
        a[3*N] = r.h; a[4*N] = r.eta; a[5*N] = r.drag; a[6*N] = r.pol;
        a[7*N] = r.vh; a[8*N] = r.veta; a[9*N] = r.vdrag; a[10*N] = r.vpol;
    }
    __syncthreads();
    if (!REGISTER_FACTORS && scale != 0.) {
        if (WARP) warp_factor(scale, w.node, w.scratch, &w.invalid);
        else factor_node(w.node, scale, w.node, w.scratch, &w.invalid);
    }
}

__device__ __forceinline__ void assemble_stage(
    Work& w, const BackgroundInput& bg, double t, double wt, double scale, WarpFactors& local
) {
    assemble(w,bg,t,wt,scale);
    if (REGISTER_FACTORS) warp_factor(scale,w.node,w.scratch,&w.invalid,&local);
}

__device__ FACTOR_INLINE double evaluate(Work& w, double k, double x) {
    const int i = WARP ? physical_row() : threadIdx.x;
    double* state = w.scratch;
    const double* a = w.node;
    state[i] = x;
    __syncthreads();
    double rhs = entry(a, 1, i)*x;
    if (i > 0 && i < N) rhs += a[i]*state[i-1];
    if (i+1 < N) rhs += a[2*N+i]*state[i+1];
    if (ALIGN_EVENTS ? w.region>=2 : k*w.coeff[TAU] > EFA_TRIGGER) rhs += corrections(w.coeff, state, i, k*k);
    if (WARP) return rhs + sparse_coupled(a, 3, state);
    return rhs + coupled(a, x, 3, state+WIDTH);
}

__device__ FACTOR_INLINE double solve_stage(Work& w, double rhs, const WarpFactors& local) {
    if (WARP) return warp_solve(w.node, rhs, w.scratch, local);
    return inverse(w.node, rhs, w.scratch, w.scratch+WIDTH);
}

// Compute d(A*x) = (dD+dC)*x + (D+C)*dx + dU*(V*x) + U*(dV*x+V*dx).
// Never differentiate a pivot choice or a matrix factorization.
__device__ __noinline__ double direction(
    Work& w, double k, bool rsa, int col, double x, double dx, bool left=false
) {
    const int i = WARP ? physical_row() : threadIdx.x;
    const double* a = w.node;
    const double* p = w.coeff;
#if RODAS
    if (left) { a=w.left_node; p=w.left_coeff; }
#endif
    const double* dp = p + col*STRIDE;
    const double kt = k*p[TAU];
    if (ALIGN_EVENTS) rsa=w.region>=3;
    bool ufa=ALIGN_EVENTS ? w.region>=1 : kt>UFA_TRIGGER;
    bool fluid=ALIGN_EVENTS ? w.region>=2 : kt>EFA_TRIGGER;
    double* s = w.scratch;
    double* ds = s+WIDTH;
    double* parts = ds+WIDTH;
    s[i] = x;
    ds[i] = dx;
    __syncthreads();
    Row<double> r = {};
    double rhs = 0.;
    if (i < N) {
        r = hierarchy(dp, k, i, rsa, ufa, fluid, true);
        if (rsa) radiation_tangent(r, p, dp, a[7*N+i], k*k, i);
        rhs = r.diag*x + a[N+i]*dx;
        if (i > 0) rhs += r.lower*s[i-1] + a[i]*ds[i-1];
        if (i+1 < N) rhs += r.upper*s[i+1] + a[2*N+i]*ds[i+1];
        if (fluid) rhs += corrections(dp, s, i, k*k) + corrections(p, ds, i, k*k);
    }
    const double du[4] = {r.h, r.eta, r.drag, r.pol};
    const double dv[4] = {r.vh, r.veta, r.vdrag, r.vpol};
    if (WARP) return rhs + sparse_derivative(a, du, dv, s);
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        double v = entry(a, 7+c, i);
        double f = v*x, df = dv[c]*x + v*dx;
        #pragma unroll
        for (int offset = 16; offset; offset >>= 1) {
            f += __shfl_down_sync(0xffffffff, f, offset);
            df += __shfl_down_sync(0xffffffff, df, offset);
        }
        if ((i & 31) == 0) {
            parts[8*c+(i>>5)] = f;
            parts[8*c+4+(i>>5)] = df;
        }
    }
    __syncthreads();
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        const double* f = parts+8*c;
        rhs += du[c]*((f[0]+f[1])+(f[2]+f[3]));
        rhs += entry(a, 3+c, i)*((f[4]+f[5])+(f[6]+f[7]));
    }
    __syncthreads();
    return rhs;
}

@MIXED@
@RODAS@

// The PID rule has p=0.25, i=0.8, d=0 and error order 5. The scale
// factor is detached as in Diffrax. Propagate the time shift from the
// differentiable start until clipping at an RSA jump or at ln(a)=0.
struct Controller {
    double t, end, wt, wend, previous;
    int trials, accepted;
};

__device__ __noinline__ bool adjust(
    Controller& control, Work& w, double normalized, double cut, int samples
) {
    const int i = threadIdx.x;
    double v = normalized*normalized;
    #pragma unroll
    for (int offset = 16; offset; offset >>= 1)
        v += __shfl_down_sync(0xffffffff, v, offset);
    if ((i & 31) == 0) w.scratch[i>>5] = v;
    __syncthreads();
    if (i == 0) {
        double* p = w.scratch;
        double error = sqrt(((p[0]+p[1])+(p[2]+p[3]))/N);
        if (!isfinite(error)) w.invalid = 3;
        bool keep = FIXED || error < 1.;
        double factor = error == 0. ? 10. : 0.9*pow(1./error,0.21)*pow(control.previous,-0.05);
        factor = keep ? fmax(1., fmin(10., factor)) : fmax(0.2, fmin(0.9, factor));
        double dt = (control.end-control.t)*factor;
        double dw = (control.wend-control.wt)*factor;
        double cap = STEP_CEILING;
#if PHASE_LIMIT
        // Extra headroom vanishes at the first dense-output time.
        const double gap = w.first_save-(keep ? control.end : control.t);
        if (gap > 0.) {
            double x = fmin(1., 2.*gap);
            cap += (x*x*(3.-2.*x))*(.1/sqrt(1.+w.frequency*w.frequency));
        }
#endif
        if (dt >= cap) { dt = cap; dw = 0.; }
        ++control.trials;
        if (keep) {
            ++control.accepted;
            control.previous = error == 0. ? 1. : 1./error;
            control.t = control.end;
            control.wt = control.wend;
        }
        if (FIXED) {
            control.end = control.t + 0.01;
            control.wend = control.wt;
        } else if (ALIGN_EVENTS) {
            double limit = control.t < 0. ? w.events.t[w.events.region(control.t)+1] : 0.;
            control.end=fmin(limit,control.t+dt);
            if (control.t<0.) w.region=w.events.region(control.t);
        } else {
            control.end = control.t + dt;
            control.wend = control.wt + dw;
            double before = nextafter(cut, -1.e300);
            if (control.t == before || control.t == cut) {
                control.t = nextafter(cut, 1.e300);
                control.wt = 0.;
            }
            if (control.t < cut && control.end > before) {
                control.end = before;
                control.wend = 0.;
            }
            if (control.end >= 0.) {
                control.end = keep ? 0. : 0.5*control.t;
                control.wend = keep ? 0. : 0.5*control.wt;
            }
        }
        if (control.t < 0. && control.end <= control.t) w.invalid = 4;
        if (control.trials >= MAX_STEPS && (FIXED ? control.accepted < samples : control.t < 0.))
            w.invalid = 5;
        w.scratch[4] = keep ? 1. : 0.;
    }
    __syncthreads();
    return w.scratch[4] != 0.;
}

__device__ __forceinline__ double dense(
    double x, double y, double y1, double left, double right
) {
    double a = left + right + 2.*y - 2.*y1;
    double b = -2.*left - right - 3.*y + 3.*y1;
    return ((a*x+b)*x+left)*x+y;
}

__device__ __forceinline__ double dense_slope(
    double x, double y, double y1, double left, double right
) {
    double a = left + right + 2.*y - 2.*y1;
    double b = -2.*left - right - 3.*y + 3.*y1;
    return (3.*a*x+2.*b)*x+left;
}

extern "C" __global__ void evolve(
    const double* __restrict__ knots, const double* __restrict__ starts,
    const double* __restrict__ cuts, const double* __restrict__ initial,
    const double* __restrict__ save, const double* __restrict__ waves,
    double* __restrict__ out, int* __restrict__ stats,
    int width, int rows, int samples
) {
    __shared__ Work w;
    __shared__ Controller ctrl;
    const int i = WARP ? physical_row() : threadIdx.x;
    const int blocks = gridDim.x, batch_size = blocks/width;
    // Launch expensive high-k modes first without changing output order.
    const int b = DESCENDING ? (blockIdx.x%batch_size)*width + width-1 - blockIdx.x/batch_size
                             : blockIdx.x;
    const int cosmo = b/width;
    const int batch = blocks/width;
    const double k = waves[b%width];
    // The RSA predicate is strictly t > cut. If the first sampled
    // crossing is today there is no RSA interval in the solve. Stepping
    // to nextafter(0, -infinity) would leave the final save unwritten.
    const double cut = cuts[b] == 0. ? 1. : cuts[b];
    const double atol = k > LIMBER ? ATOL2 : k > SPLIT ? ATOL1 : ATOL0;
    const double rtol = k > LIMBER ? RTOL2 : k > SPLIT ? RTOL1 : RTOL0;
    const int slot = i < N ? SLOT[i] : -1;
    BackgroundInput bg;
    bg.knots = knots + cosmo*rows*STRIDE;
    bg.column_stride = batch*rows*STRIDE;
    bg.k = k;
    bg.cut = cut;
    double y[NC];
    #pragma unroll
    for (int c = 0; c < NC; ++c) {
        bg.dstart[c] = starts[c*blocks+b];
        y[c] = i < N ? initial[(c*blocks+b)*N+i] : 0.;
    }
    if (i == 0) {
        double t0 = starts[b];
#if PHASE_LIMIT
        w.first_save = save[cosmo*samples];
#endif
        ctrl = {t0, t0+fmin(0.01, STEP_CEILING), 1., 1., 1., 0, 0};
        w.invalid = (t0 >= -20. && t0 < 0. && cut > t0+0.01 && k > 0. &&
                    (FIXED || save[cosmo*samples] >= t0)) ? 0 : 6;
    }
    __syncthreads();
    if (ALIGN_EVENTS) {
        find_events(w.events,bg,ctrl.t,&w.invalid);
        if (i==0) {
            ctrl.end=fmin(ctrl.end,w.events.t[1]);
            w.region=0;
        }
        __syncthreads();
    }
    int index = 0;
    while (!w.invalid && (FIXED ? ctrl.accepted < samples : ctrl.t < 0.)) {
        const double t = ctrl.t, end = ctrl.end;
        const double dt = FIXED ? 0.01 : end-t;
        if (ALIGN_EVENTS) transport(w.events,bg,t,dt);
        const double wt = ALIGN_EVENTS ? 0. : ctrl.wt, dw = ALIGN_EVENTS ? 1. : ctrl.wend-wt;
        double result[NC];
#if RODAS
        RosenbrockStep step;
        double norm=step.advance(w,bg,y,result,t,dt,wt,dw,atol,rtol);
#else
        const double scale = GAMMA*dt;
        double f[NC][7];
        assemble(w, bg, t, wt, 0.);
        f[0][0] = evaluate(w, k, y[0]);
        #pragma unroll
        for (int c = 1; c < NC; ++c)
            f[c][0] = direction(w, k, t>cut, c, y[0], y[c]);
        double penalty = 0.;
        WarpFactors local;
        #pragma unroll
        for (int stage = 0; stage < 6; ++stage) {
            const double node = t+C_STAGE[stage]*dt;
            if (stage < 5) assemble_stage(w, bg, node, wt+C_STAGE[stage]*dw, scale, local);
            double transport[NC];
            #pragma unroll
            for (int c = 0; c < NC; ++c) {
                transport[c] = 0.;
                #pragma unroll
                for (int j = 0; j < 6; ++j)
                    if (j <= stage) transport[c] += LOWER[6*stage+j]*f[c][j];
            }
            const double base = y[0] + dt*transport[0];
            double u = solve_stage(w, evaluate(w, k, base), local);
            double residual = u - evaluate(w, k, base+scale*u);
            double correction = solve_stage(w, residual, local);
            penalty += fabs(scale*correction);
            f[0][stage+1] = u-correction;
            result[0] = base + scale*f[0][stage+1];
            #pragma unroll
            for (int c = 1; c < NC; ++c) {
                // Differentiate the physical implicit equation:
                // (I-s A) df = dA (base+s f) + A (d_base + ds f).
                double db = y[c] + dt*transport[c]
                            + (ALIGN_EVENTS ? bg.step[c] : dw*bg.dstart[c])*(transport[0]+GAMMA*f[0][stage+1]);
                double rhs = direction(w, k, node>cut, c, result[0], db);
                f[c][stage+1] = solve_stage(w, rhs, local);
                result[c] = db + scale*f[c][stage+1];
            }
        }
        double error = 0.;
        #pragma unroll
        for (int j = 0; j < 7; ++j) error += ERROR[j]*f[0][j];
        double norm = (fabs(dt*error)+100.*penalty)/(atol + rtol*fmax(fabs(y[0]),fabs(result[0])));
#endif
        bool invalid = false;
        #pragma unroll
        for (int c = 0; c < NC; ++c) invalid |= !isfinite(result[c]);
        if (__syncthreads_or(invalid)) {
            if (i == 0) w.invalid = 7;
            __syncthreads();
            break;
        }
        bool keep = adjust(ctrl, w, i < N ? norm : 0., cut, samples);
        if (keep && !w.invalid) {
            // Diffrax's third-order Hermite interpolation uses the first
            // and last stage slopes. Never save a rejected interval.
            while (index < samples && (FIXED ? index < ctrl.accepted : save[cosmo*samples+index] <= end)) {
                if (slot >= 0) {
                    double x = FIXED ? 1. : (save[cosmo*samples+index]-t)/dt;
                    double slope_y=0.;
#if !RODAS
                    slope_y = dense_slope(x,y[0],result[0],dt*f[0][0],dt*f[0][6]);
#endif
                    #pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        double dh = c ? (ALIGN_EVENTS ? bg.step[c] : dw*bg.dstart[c]) : 0.;
#if RODAS
                        double value=step.extension(c,x,y[c],result[c],slope_y);
#else
                        double left = dt*f[c][0] + dh*f[0][0];
                        double right = dt*f[c][6] + dh*f[0][6];
                        double value = dense(x,y[c],result[c],left,right);
#endif
                        if (c && !FIXED) {
                            double time_dot = save[(c*batch+cosmo)*samples+index];
                            double source_dot = ALIGN_EVENTS ? bg.shift[c]+x*dh : (wt+x*dw)*bg.dstart[c];
                            value += slope_y*(time_dot-source_dot)/dt;
                        }
                        out[((c*blocks+b)*samples+index)*KEEP+slot] = FIXED ? result[c] : value;
                    }
                }
                ++index;
            }
            #pragma unroll
            for (int c = 0; c < NC; ++c) y[c] = result[c];
        }
        __syncthreads();
    }
    if (i == 0) {
        stats[4*b] = w.invalid ? w.invalid : (index == samples ? 0 : 8);
        stats[4*b+1] = ctrl.trials;
        stats[4*b+2] = ctrl.trials-ctrl.accepted;
        stats[4*b+3] = index;
    }
    // Fail closed even if a caller forgets to read the status array.
    if ((w.invalid || index != samples) && slot >= 0) {
        for (int c = 0; c < NC; ++c)
            for (int j = 0; j < samples; ++j)
                out[((c*blocks+b)*samples+j)*KEEP+slot] = __longlong_as_double(0x7ff8000000000000LL);
    }
}
