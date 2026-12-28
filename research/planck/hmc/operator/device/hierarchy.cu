// One row of the linear scalar hierarchy. Included by CUDA and by the
// independent host matrix check. Values of the background depend on ln(a)
// and cosmology only. Approximation flags are supplied by the caller.
enum BackgroundIndex { @FIELDS@ };
constexpr int STRIDE = 64;
constexpr int CDM = 1, BARYON = 2, PHOTON = 4, POL = 17, RAD = 28;
constexpr int MASS = 46, BIN = 18, FLUID = 100;
constexpr int UFA_TRIGGER = 30, EFA_TRIGGER = 31;

template <class T> struct Row {
    T lower, diag, upper, h, eta, drag, pol;
    T vh, veta, vdrag, vpol;
};

template <class T, class Fields>
__device__ __forceinline__ Row<T> hierarchy_fields(
    Fields p, double k, int i, bool rsa, bool ufa, bool fluid, bool tangent
) {
    const double k2 = k*k;
    const T g = p[G], stream = k*g;
    // Constants differentiate to zero. All other terms are linear in
    // the table entries, apart from the RSA substitution (see below).
    const double one = tangent ? 0. : 1.;
    Row<T> a = {};
    if (i == 0) {
        a.eta = one;
        a.vh = k2*p[H0];
    } else if (i == CDM) {
        a.h = -0.5*one;
        a.vh = p[HC];
    } else if (i == BARYON) {
        a.h = -0.5*one;
        a.upper = -g;
        a.vh = p[HB];
    } else if (i == BARYON+1) {
        a.lower = k2*p[SOUND];
        a.diag = -one;
        a.drag = p[DRAG];
        a.veta = p[EB]/k2;
        a.vdrag = -one;
    } else if (i < MASS) {
        if (!rsa) {
            if (i >= POL && i < RAD) {
                const int l = i-POL;
                a.diag = -p[OPACITY];
                if (l == 10) {
                    a.lower = stream;
                    a.diag -= 11.*p[GT];
                } else {
                    a.lower = (l/(2.*l+1.))*stream;
                    a.upper = -((l+1.)/(2.*l+1.))*stream;
                }
                if (l == 0 || l == 2) {
                    a.pol = (l == 0 ? 0.5 : 0.1)*p[OPACITY];
                    a.vpol = one;
                }
            } else {
                const bool photon = i < POL;
                const int l = i-(photon ? PHOTON : RAD);
                const int last = photon ? 12 : 17;
                if (l == 0) {
                    a.upper = -(4./3.)*g;
                    a.h = -(2./3.)*one;
                    a.vh = photon ? p[HG] : p[HR];
                } else if (l == 1) {
                    a.lower = 0.25*k2*g;
                    a.upper = -k2*g;
                    a.veta = (photon ? p[EG] : p[ER])/k2;
                    if (photon) {
                        a.drag = -p[OPACITY];
                        a.vdrag = one;
                    }
                } else if (!photon && ufa) {
                    if (l == 2) {
                        a.lower = (2./3.)*g;
                        a.diag = -3.*p[GT];
                        a.h = one/3.;
                    }
                } else {
                    if (photon) a.diag = -p[OPACITY];
                    if (l == 2) {
                        a.lower = (4./15.)*g;
                        a.upper = -0.3*stream;
                        a.h = (2./15.)*one;
                        a.eta = 0.8*one;
                        if (photon) {
                            a.pol = 0.05*p[OPACITY];
                            a.vpol = 2.*one;
                        }
                    } else if (l == last) {
                        a.lower = stream;
                        a.diag -= (last+1.)*p[GT];
                    } else {
                        a.lower = ((l == 3 ? 6. : l)/(2.*l+1.))*stream;
                        a.upper = -((l+1.)/(2.*l+1.))*stream;
                    }
                }
            }
        }
    } else if (i < FLUID) {
        const int bin = (i-MASS)/BIN, l = (i-MASS)%BIN;
        if (l == 0) a.vh = p[HM0+bin];
        if (l == 1) a.veta = p[EM0+bin]/k2;
        if (!fluid) {
            const double dlnf = one*(bin == 0 ? @DF0@ : bin == 1 ? @DF1@ : @DF2@);
            const T v = p[FREE0+bin];
            if (l == 0) {
                a.upper = -v;
                a.h = dlnf/6.;
            } else if (l == 1) {
                a.lower = (k2/3.)*v;
                a.upper = -2.*a.lower;
            } else if (l == 2) {
                a.lower = 0.4*v;
                a.upper = -0.6*k*v;
                a.h = -dlnf/15.;
                a.eta = -0.4*dlnf;
            } else if (l == BIN-1) {
                a.lower = k*v;
                a.diag = -double(BIN)*p[GT];
            } else {
                a.lower = (k*l/(2.*l+1.))*v;
                a.upper = -(k*(l+1.)/(2.*l+1.))*v;
            }
        }
    } else if (i == FLUID) {
        a.vh = p[HF];
        if (fluid) {
            a.diag = p[M00];
            a.upper = p[M01];
            a.h = p[MH0];
        }
    } else if (i == FLUID+1) {
        a.veta = p[EF]/k2;
        if (fluid) {
            a.lower = k2*p[M10];
            a.diag = p[M11];
            a.upper = k2*p[M12];
        }
    } else if (i == FLUID+2 && fluid) {
        a.lower = p[M21];
        a.diag = p[M22];
        a.h = p[MH2];
    }
    return a;
}

template <class T>
__device__ __forceinline__ Row<T> hierarchy(
    const T* p, double k, int i, bool rsa, bool ufa, bool fluid, bool tangent
) {
    return hierarchy_fields<T>(p,k,i,rsa,ufa,fluid,tangent);
}

template <class T, class Fields>
__device__ __forceinline__ void substitute_radiation(
    Row<T>& row, Fields p, double k2, int i
) {
    T photon = (p[RSA_H]+p[RSA_HK]/k2)*row.vh;
    if (i == 0) photon += p[RSA_ETA];
    if (i == BARYON) photon += p[RSA_D];
    if (i == BARYON+1) photon += p[RSA_TK]/k2;
    row.veta += (p[EG]*photon + p[ER]*p[RSA_H]*row.vh)/k2;
    row.vdrag += photon;
}

// C acts on the nine frozen hierarchy moments after the fluid switch.
// Its input rows have exactly zero slopes. For the stage and its residual
// the inverse only sees RHS with those rows zero, so C enters field() only.
__device__ __forceinline__ double corrections(
    const double* p, const double* x, int i, double k2
) {
    double result = 0.;
    if (i >= FLUID && i < FLUID+3) {
        #pragma unroll
        for (int b = 0; b < 3; ++b) {
            const double* y = x + MASS + b*BIN;
            if (i == FLUID) result += p[C00+b]*y[0] + p[C01+b]*y[1];
            if (i == FLUID+1)
                result += k2*(p[C10+b]*y[0]+p[C12+b]*y[2]) + p[C11+b]*y[1];
            if (i == FLUID+2) result += p[C21+b]*y[1] + p[C22+b]*y[2];
        }
    }
    return result;
}

// Six consecutive knots. The endpoints have three ghost knots so this
// stencil also covers Kvaerno's internal c > 1 at the last trial.
__device__ __forceinline__ double interpolate(
    const double* knots, int j, double f
) {
    const double a = f+2., b = f+1., c = f, d = f-1., e = f-2., h = f-3.;
    double left = -b*c*knots[j]/120. + a*c*knots[STRIDE+j]/24.
                  - a*b*knots[2*STRIDE+j]/12.;
    double right = e*h*knots[3*STRIDE+j]/12. - d*h*knots[4*STRIDE+j]/24.
                   + d*e*knots[5*STRIDE+j]/120.;
    return d*e*h*left + a*b*c*right;
}

// Derivative of the same Lagrange polynomial with respect to f.
__device__ __forceinline__ double slope(
    const double* knots, int j, double f
) {
    double a = f+2., b = f+1., c = f, d = f-1., e = f-2., h = f-3.;
    double l = -b*c*knots[j]/120. + a*c*knots[STRIDE+j]/24.
               - a*b*knots[2*STRIDE+j]/12.;
    double dl = -(b+c)*knots[j]/120. + (a+c)*knots[STRIDE+j]/24.
                - (a+b)*knots[2*STRIDE+j]/12.;
    double r = e*h*knots[3*STRIDE+j]/12. - d*h*knots[4*STRIDE+j]/24.
               + d*e*knots[5*STRIDE+j]/120.;
    double dr = (e+h)*knots[3*STRIDE+j]/12. - (d+h)*knots[4*STRIDE+j]/24.
                + (d+e)*knots[5*STRIDE+j]/120.;
    return (d*e+d*h+e*h)*l + d*e*h*dl + (a*b+a*c+b*c)*r + a*b*c*dr;
}

__device__ __forceinline__ void radiation_tangent(
    Row<double>& row, const double* p, const double* dp, double vh, double k2, int i
) {
    double photon = (p[RSA_H]+p[RSA_HK]/k2)*vh;
    double dot = (dp[RSA_H]+dp[RSA_HK]/k2)*vh + (p[RSA_H]+p[RSA_HK]/k2)*row.vh;
    if (i == 0) { photon += p[RSA_ETA]; dot += dp[RSA_ETA]; }
    if (i == BARYON) { photon += p[RSA_D]; dot += dp[RSA_D]; }
    if (i == BARYON+1) { photon += p[RSA_TK]/k2; dot += dp[RSA_TK]/k2; }
    row.veta += (dp[EG]*photon + p[EG]*dot + dp[ER]*p[RSA_H]*vh
                 + p[ER]*(dp[RSA_H]*vh+p[RSA_H]*row.vh))/k2;
    row.vdrag += dot;
}
