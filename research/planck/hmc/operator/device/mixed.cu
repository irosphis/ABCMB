// Partial time derivative of the nonautonomous RHS, differentiated
// along a physical parameter direction. The jet propagates the mixed
// product through the RSA substitution and the four low-rank sources.
struct Jet {
    double value, time, parameter, mixed;
    __device__ Jet(double a=0., double t=0., double u=0., double m=0.)
        : value(a), time(t), parameter(u), mixed(m) {}
    __device__ Jet operator-() const { return {-value,-time,-parameter,-mixed}; }
    __device__ Jet& operator+=(const Jet& a) {
        value+=a.value; time+=a.time; parameter+=a.parameter; mixed+=a.mixed;
        return *this;
    }
    __device__ Jet& operator-=(const Jet& a) { return *this+=-a; }
};
__device__ __forceinline__ Jet operator+(Jet a, const Jet& b) {return a+=b;}
__device__ __forceinline__ Jet operator-(Jet a, const Jet& b) {return a-=b;}
__device__ __forceinline__ Jet operator*(const Jet& a, const Jet& b) {
    return {a.value*b.value, a.time*b.value+a.value*b.time,
            a.parameter*b.value+a.value*b.parameter,
            a.mixed*b.value+a.time*b.parameter+a.parameter*b.time+a.value*b.mixed};
}
__device__ __forceinline__ Jet operator/(const Jet& a, double b) {
    return {a.value/b,a.time/b,a.parameter/b,a.mixed/b};
}

__device__ __forceinline__ double second_slope(const double* p,int i,double x) {
    // Differentiate the two factored cubics in slope() once more.
    double a=x+2., b=x+1., c=x, d=x-1., e=x-2., h=x-3.;
    double u=-p[i]/120.,v=p[i+STRIDE]/24.,w=-p[i+2*STRIDE]/12.;
    double r=p[i+3*STRIDE]/12.,s=-p[i+4*STRIDE]/24.,t=p[i+5*STRIDE]/120.;
    return 2.*((d+e+h)*(u*b*c+v*a*c+w*a*b)
               +(d*e+d*h+e*h)*(u*(b+c)+v*(a+c)+w*(a+b))+d*e*h*(u+v+w)
               +(a+b+c)*(r*e*h+s*d*h+t*d*e)
               +(a*b+a*c+b*c)*(r*(e+h)+s*(d+h)+t*(d+e))+a*b*c*(r+s+t));
}

__device__ __forceinline__ int feedback_slot(int i) {
    if (i<7) return i;
    if (i==POL) return 7;
    if (i==POL+2) return 8;
    if (i==RAD || i==RAD+1) return 9+i-RAD;
    if (i>=MASS && i<FLUID && (i-MASS)%BIN<2)
        return 11+2*((i-MASS)/BIN)+(i-MASS)%BIN;
    if (i==FLUID || i==FLUID+1) return 17+i-FLUID;
    return -1;
}

__device__ __forceinline__ void store_jet(double* p, int i, const Jet& v) {
    p[4*i]=v.value; p[4*i+1]=v.time; p[4*i+2]=v.parameter; p[4*i+3]=v.mixed;
}
__device__ __forceinline__ Jet load_jet(const double* p, int i) {
    return {p[4*i],p[4*i+1],p[4*i+2],p[4*i+3]};
}

struct JetFields {
    const double* p;
    __device__ __forceinline__ Jet operator[](int i) const {return load_jet(p,i);}
};

// Only called at the left endpoint. The local polynomial time derivative
// includes the displacement of the evaluation time in the selected direction.
__device__ __noinline__ double mixed_tendency(
    Work& w, const BackgroundInput& bg, double t, double wt, int c, double x, double dx
) {
    const int th=threadIdx.x, i=physical_row();
    const double k=bg.k;
    const double* p=w.coeff;
    const double* pt=p+NC*STRIDE;
    double* ptu=w.scratch;
    double* data=ptu+STRIDE;
    double* y=data+4*STRIDE;
    double* dy=y+WIDTH;
    double* vectors=dy+WIDTH;
    double* parts=vectors+4*4*19;
    static_assert(5*STRIDE+2*WIDTH+4*4*19+16<=7*WIDTH, "Check jet scratch size");
    __syncthreads();
    if (th<STRIDE) {
        double u=(t+20.)*RATE;
        const double* knots=bg.knots+(int(u)+1)*STRIDE;
        double f=u-int(u);
        double shift=ALIGN_EVENTS ? bg.shift[c] : wt*bg.dstart[c];
        double q=RATE*slope(knots+c*bg.column_stride,th,f)
                + double(RATE)*RATE*shift*second_slope(knots,th,f);
        ptu[th]=q;
        store_jet(data,th,{p[th],pt[th],p[th+c*STRIDE],q});
    }
    y[i]=x;
    dy[i]=dx;
    __syncthreads();
    bool rsa=ALIGN_EVENTS ? bg.region>=3 : t>bg.cut;
    bool ufa=ALIGN_EVENTS ? bg.region>=1 : k*p[TAU]>UFA_TRIGGER;
    bool fluid=ALIGN_EVENTS ? bg.region>=2 : k*p[TAU]>EFA_TRIGGER;
    Row<Jet> r={};
    double rhs=0.;
    if (i<N) {
        JetFields fields{data};
        r=hierarchy_fields<Jet>(fields,k,i,rsa,ufa,fluid,false);
        if (rsa) substitute_radiation(r,fields,k*k,i);
        rhs=r.diag.mixed*x+r.diag.time*dx;
        if (i>0) rhs+=r.lower.mixed*y[i-1]+r.lower.time*dy[i-1];
        if (i+1<N) rhs+=r.upper.mixed*y[i+1]+r.upper.time*dy[i+1];
        if (fluid) rhs+=corrections(ptu,y,i,k*k)+corrections(pt,dy,i,k*k);
        int slot=feedback_slot(i);
        if (slot>=0) {
            store_jet(vectors,slot,r.vh);
            store_jet(vectors,19+slot,r.veta);
            store_jet(vectors,38+slot,r.vdrag);
            store_jet(vectors,57+slot,r.vpol);
        }
    }
    __syncthreads();
    int lane=th&31, channel=th>>5;
    Jet val;
    if (lane<19) {
        int j=feedback_row(lane);
        val=load_jet(vectors,19*channel+lane)*Jet(y[j],0.,dy[j],0.);
    }
    Jet sums={sum_warp(val.value),sum_warp(val.time),sum_warp(val.parameter),sum_warp(val.mixed)};
    if (lane==0) store_jet(parts,channel,sums);
    __syncthreads();
    rhs+=(r.h*load_jet(parts,0)).mixed+(r.eta*load_jet(parts,1)).mixed
        +(r.drag*load_jet(parts,2)).mixed+(r.pol*load_jet(parts,3)).mixed;
    __syncthreads();
    return rhs;
}
