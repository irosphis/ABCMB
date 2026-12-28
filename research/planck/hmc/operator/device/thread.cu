// One lane owns an adaptive trajectory. Each phase evolves only rows
// with nonzero slopes. Frozen moments still enter the physical field.
template<int R>
__device__ __forceinline__ Row<Scalar> row(
    const Scalar* p, Scalar k, int phase, int i, bool slope, const Scalar* ref=nullptr
) {
    auto r=hierarchy(p,k,i,R==3,phase!=0,R>=2,slope);
    if (R==3) {
        if (slope) {
            Scalar vh=hierarchy(ref,k,i,true,true,true,false).vh;
            radiation_tangent(r,ref,p,vh,k*k,i);
        } else substitute_radiation(r,p,k*k,i);
    }
    return r;
}

struct Trace {
    const double* knots;
    const double* save;
    double* output;
    Scalar k, atol, rtol;
    double t, end, previous, limits[5];
    Scalar y[103];
    int count, accepted, index, samples, fail;
};

__device__ __forceinline__ double time_of(const double* knots, double target) {
    const double* tau=knots+TAU;
    int lo=3, hi=3+20*RATE;
    if (target>=tau[hi*STRIDE]) return 0.;
    while (hi-lo>1) {
        int m=(lo+hi)>>1;
        if (tau[m*STRIDE]<=target) lo=m;
        else hi=m;
    }
    const double* p=knots+(lo-2)*STRIDE;
    double x=(target-tau[lo*STRIDE])/(tau[(lo+1)*STRIDE]-tau[lo*STRIDE]);
    #pragma unroll
    for(int j=0;j<2;++j)
        x=fmin(1.,fmax(0.,x+(target-interpolate(p,TAU,x))/slope(p,TAU,x)));
    return (lo-3+x)/RATE-20.;
}

template<int R>
__device__ __forceinline__ int full_index(int i) {
    if (COMPLETE || R==0) return i;
    constexpr int top=R==2 ? 31:4;
    return i<top ? i : FLUID+i-top;
}

template<int R>
__device__ __forceinline__ int compact_index(int i) {
    if (COMPLETE) return i;
    if (R==0) return i<FLUID ? i:-1;
    constexpr int top=R==2 ? 31:4;
    return i<top ? i : (i>=FLUID ? top+i-FLUID:-1);
}

template<int R>
__device__ constexpr int dimension() {
    return COMPLETE ? N:(R==0?100:(R==2?34:7));
}

template<int R> struct System;
@SYSTEMS@

template<int R>
__device__ __forceinline__ Scalar read_component(int i,const Scalar* state,const Scalar* base) {
    const int j=compact_index<R>(i);
    return j<0 ? state[i]:base[j];
}

template<int R,bool T>
__device__ __noinline__ void evaluate_rows(
    const Scalar* p,const Scalar* ref,Scalar k,int phase,const Scalar* state,
    const Scalar* base,Scalar* field
) {
    constexpr int count=dimension<R>();
    Scalar sum[4]={},dot[4]={};
    #pragma unroll
    for(int j=0;j<19;++j) {
        int i=feedback_row(j);
        Scalar x=read_component<R>(i,state,base);
        auto a=row<R>(p,k,phase,i,false);
        sum[0]+=a.vh*x; sum[1]+=a.veta*x; sum[2]+=a.vdrag*x; sum[3]+=a.vpol*x;
        if(T) {
            auto d=row<R>(ref,k,phase,i,true,p);
            dot[0]+=d.vh*x; dot[1]+=d.veta*x; dot[2]+=d.vdrag*x; dot[3]+=d.vpol*x;
        }
    }
    #pragma unroll
    for(int j=0;j<count;++j) {
        int i=full_index<R>(j);
        const Scalar* coeff=T?ref:p;
        auto r=row<R>(coeff,k,phase,i,T,p);
        Scalar v=r.diag*base[j];
        if(j) v+=r.lower*base[j-1];
        if(j+1<count) v+=r.upper*base[j+1];
        if(R>=2 && i>=FLUID) v+=corrections(coeff,state,i,k*k);
        v+=r.h*sum[0]+r.eta*sum[1]+r.drag*sum[2]+r.pol*sum[3];
        if(T) {
            auto a=row<R>(p,k,phase,i,false);
            v+=a.h*dot[0]+a.eta*dot[1]+a.drag*dot[2]+a.pol*dot[3];
        }
        field[j]=v;
    }
}

__device__ __noinline__ void sample_background(
    const double* knots,double t,Scalar* p,Scalar* d
) {
    double u=(t+20.)*RATE;
    int index=int(u);
    double f=u-index;
    knots+=(index+1)*STRIDE;
    #pragma unroll 4
    for(int j=0;j<STRIDE;++j) {
        p[j]=interpolate(knots,j,f);
        if(d) d[j]=RATE*slope(knots,j,f);
    }
}

template<int R>
__device__ __noinline__ void interval(Trace& s,int phase) {
    constexpr int count=dimension<R>();
    const double limit=s.limits[phase+1];
    Scalar p[STRIDE],dp[STRIDE],m[System<R>::SIZE];
    Scalar f[8][count],base[count],tendency[count];
    while(s.t<limit && s.count<MAX_STEPS) {
        double end=fmin(s.end,limit);
        const double h=end-s.t;
        const Accumulator step=h;
        const Scalar scale=Accumulator(GAMMA)*step;
        if (!(h>0.)) { s.fail=4; return; }
        ++s.count;
        sample_background(s.knots,s.t,p,dp);
        if(!System<R>::factor(p,s.k,phase,scale,m)) { s.fail=1; return; }
        #pragma unroll 4
        for(int j=0;j<count;++j) base[j]=s.y[full_index<R>(j)];
        evaluate_rows<R,true>(p,dp,s.k,phase,s.y,base,tendency);
        #pragma unroll 1
        for(int stage=0;stage<8;++stage) {
            if(stage>0 && stage<6) {
                sample_background(s.knots,s.t+R_TIME[stage]*h,p,nullptr);
                #pragma unroll 4
                for(int j=0;j<count;++j) {
                    Accumulator v=s.y[full_index<R>(j)];
                    #pragma unroll
                    for(int z=0;z<5;++z) if(z<stage) v+=Accumulator(R_A[8*stage+z])*f[z][j];
                    base[j]=v;
                }
            } else if(stage>=6) {
                #pragma unroll 4
                for(int j=0;j<count;++j) base[j]+=f[stage-1][j];
            }
            evaluate_rows<R,false>(p,nullptr,s.k,phase,s.y,base,f[stage]);
            #pragma unroll 4
            for(int j=0;j<count;++j) {
                Accumulator a=0.;
                #pragma unroll
                for(int z=0;z<7;++z) if(z<stage) a+=Accumulator(R_C[8*stage+z])*f[z][j];
                f[stage][j]=scale*(f[stage][j]+step*Accumulator(R_D[stage])*tendency[j])
                              +Accumulator(GAMMA)*a;
            }
            System<R>::solve(m,f[stage]);
        }
        double error=0.;
        bool finite=true;
        #pragma unroll 4
        for(int j=0;j<count;++j) {
            double v=base[j]+f[7][j];
            finite &= isfinite(v);
            double u=f[7][j]/(s.atol+s.rtol*fmax(fabs(double(s.y[full_index<R>(j)])),fabs(v)));
            error+=u*u;
        }
        error=sqrt(error/N);
        if(!finite || !isfinite(error)) { s.fail=3; return; }
        bool keep=error<1.;
        double scale_h=error==0.?10.:.9*pow(1./error,.21)*pow(s.previous,-.05);
        scale_h=keep ? fmax(1.,fmin(10.,scale_h)) : fmax(.2,fmin(.9,scale_h));
        if(keep) {
            ++s.accepted;
            while(s.index<s.samples && s.save[s.index]<=end) {
                const double u=(s.save[s.index]-s.t)/h;
                #pragma unroll 1
                for(int slot=0;slot<KEEP;++slot) {
                    int i=SAVE_ROW[slot];
                    int j=compact_index<R>(i);
                    double value=s.y[i];
                    if(j>=0) {
                        double a=0.,b=0.,c=0.;
                        #pragma unroll
                        for(int z=0;z<8;++z) {
                            a+=R_DENSE[z]*f[z][j];
                            b+=R_DENSE[8+z]*f[z][j];
                            c+=R_DENSE[16+z]*f[z][j];
                        }
                        value=(1.-u)*value+u*(base[j]+f[7][j]+(1.-u)*(a+u*(b+u*c)));
                    }
                    s.output[s.index*KEEP+slot]=value;
                }
                ++s.index;
            }
            #pragma unroll 4
            for(int j=0;j<count;++j) s.y[full_index<R>(j)]=base[j]+f[7][j];
            s.t=end;
            s.previous=error==0.?1.:1./error;
        }
        s.end=s.t+fmin(.03,h*scale_h);
    }
}

extern "C" __global__ void independent(
    const double* knots, const double* starts, const double* cuts,const double* initial,
    const double* saves,const double* waves,double* out,int* stats,
    int width,int rows,int samples,int batch
) {
    int id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=batch*width) return;
    int b=(id%batch)*width+width-1-id/batch;
    Trace s;
    s.knots=knots+(b/width)*rows*STRIDE;
    s.save=saves+(b/width)*samples;
    s.samples=samples;
    s.output=out+b*samples*KEEP;
    s.k=waves[b%width];
    s.atol=s.k>LIMBER?ATOL2:(s.k>SPLIT?ATOL1:ATOL0);
    s.rtol=s.k>LIMBER?RTOL2:(s.k>SPLIT?RTOL1:RTOL0);
    s.t=starts[b];
    s.end=s.t+.01;
    s.previous=1.;
    s.limits[0]=s.t;
    s.limits[1]=time_of(s.knots,30./s.k);
    s.limits[2]=time_of(s.knots,31./s.k);
    s.limits[3]=fmin(0.,cuts[b]);
    s.limits[4]=0.;
    s.count=s.accepted=s.index=s.fail=0;
    #pragma unroll 4
    for(int j=0;j<N;++j) s.y[j]=initial[b*N+j];
    if (!(s.t>=-20. && s.k>0. && s.t<=s.save[0] && s.t<s.limits[1] &&
          s.limits[1]<=s.limits[2] && s.limits[2]<=s.limits[3])) s.fail=6;
    if(!s.fail) interval<0>(s,0);
    if(!s.fail) interval<0>(s,1);
    if(!s.fail) interval<2>(s,2);
    if(!s.fail) interval<3>(s,3);
    int* m=stats+b*4;
    m[0]=s.fail ? s.fail : (s.index==samples && s.t==0. ? 0:8);
    m[1]=s.count; m[2]=s.count-s.accepted; m[3]=s.index;
}
