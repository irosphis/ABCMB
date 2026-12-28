// Control experiment. Retain five PCR levels and the pivoted four-column
// feedback solve, with one serial trajectory per lane. Each hierarchy has
// at most 18 moments. The band entries vanish across chain boundaries.
template<int R> struct System {
    static constexpr int Q=dimension<R>();
    static constexpr int SIZE=15*Q+4*19;

    static __device__ __noinline__ bool factor(const double* p, double k, int phase,
                                               double scale, double* m) {
        double b[Q][7],temp[Q][7];
        double* inv=m+10*Q;
        double* left=m+15*Q;
        #pragma unroll 1
        for(int j=0;j<Q;++j) {
            auto a=row<R>(p,k,phase,full_index<R>(j),false);
            b[j][0]=-scale*a.lower; b[j][1]=1.-scale*a.diag; b[j][2]=-scale*a.upper;
            b[j][3]=scale*a.h; b[j][4]=scale*a.eta;
            b[j][5]=scale*a.drag; b[j][6]=scale*a.pol;
        }
        #pragma unroll 1
        for(int step=0;step<5;++step) {
            int stride=1<<step;
            #pragma unroll 4
            for(int j=0;j<Q;++j) {
                if(!(b[j][1]>0.) || !isfinite(b[j][1])) return false;
                inv[j]=1./b[j][1];
            }
            #pragma unroll 1
            for(int j=0;j<Q;++j) {
                int lo=j>=stride ? j-stride:j;
                int hi=j+stride<Q ? j+stride:j;
                double l=-b[j][0]*inv[lo], h=-b[j][2]*inv[hi];
                m[(2*step)*Q+j]=l;
                m[(2*step+1)*Q+j]=h;
                temp[j][1]=b[j][1]+(l*b[lo][2]+h*b[hi][0]);
                temp[j][0]=l*b[lo][0]; temp[j][2]=h*b[hi][2];
                #pragma unroll
                for(int a=3;a<7;++a)
                    temp[j][a]=b[j][a]+(l*b[lo][a]+h*b[hi][a]);
            }
            #pragma unroll 4
            for(int j=0;j<Q;++j) {
                #pragma unroll
                for(int a=0;a<7;++a) b[j][a]=temp[j][a];
            }
        }
        #pragma unroll 1
        for(int j=0;j<Q;++j) {
            if(!(b[j][1]>0.) || b[j][0]!=0. || b[j][2]!=0.) return false;
            inv[j]=1./b[j][1];
            #pragma unroll
            for(int a=3;a<7;++a) b[j][a]*=inv[j];
        }
        double core[4][8]={};
        for(int i=0;i<4;++i) { core[i][i]=1.; core[i][4+i]=1.; }
        #pragma unroll 1
        for(int slot=0;slot<19;++slot) {
            int i=feedback_row(slot), j=compact_index<R>(i);
            if(j<0) continue;
            auto a=row<R>(p,k,phase,i,false);
            double v[4]={a.vh,a.veta,a.vdrag,a.vpol};
            #pragma unroll
            for(int c=0;c<4;++c) {
                left[slot*4+c]=v[c];
                #pragma unroll
                for(int d=0;d<4;++d) core[c][d]-=v[c]*b[j][3+d];
            }
        }
        #pragma unroll
        for(int j=0;j<4;++j) {
            #pragma unroll
            for(int i=j+1;i<4;++i) if(fabs(core[i][j])>fabs(core[j][j])) {
                #pragma unroll
                for(int c=0;c<8;++c) {
                    double x=core[j][c]; core[j][c]=core[i][c]; core[i][c]=x;
                }
            }
            double diag=core[j][j];
            if(diag==0. || !isfinite(diag)) return false;
            #pragma unroll
            for(int c=0;c<8;++c) core[j][c]/=diag;
            #pragma unroll
            for(int i=0;i<4;++i) if(i!=j) {
                double v=core[i][j];
                #pragma unroll
                for(int c=0;c<8;++c) core[i][c]-=v*core[j][c];
            }
        }
        #pragma unroll 1
        for(int j=0;j<Q;++j) {
            #pragma unroll
            for(int i=0;i<4;++i) {
                double v=0.;
                #pragma unroll
                for(int c=0;c<4;++c) v+=b[j][3+c]*core[c][4+i];
                m[(11+i)*Q+j]=v;
            }
        }
        return true;
    }

    static __device__ __noinline__ void solve(const double* m,double* v) {
        double tmp[Q];
        #pragma unroll 1
        for(int step=0;step<5;++step) {
            int stride=1<<step;
            #pragma unroll 2
            for(int j=0;j<Q;++j) {
                int lo=j>=stride?j-stride:j;
                int hi=j+stride<Q?j+stride:j;
                tmp[j]=v[j]+m[(2*step)*Q+j]*v[lo]+m[(2*step+1)*Q+j]*v[hi];
            }
            #pragma unroll 4
            for(int j=0;j<Q;++j) v[j]=tmp[j];
        }
        #pragma unroll 4
        for(int j=0;j<Q;++j) v[j]*=m[10*Q+j];
        double sum[4]={};
        #pragma unroll 1
        for(int slot=0;slot<19;++slot) {
            int j=compact_index<R>(feedback_row(slot));
            if(j<0) continue;
            #pragma unroll
            for(int c=0;c<4;++c) sum[c]+=m[15*Q+4*slot+c]*v[j];
        }
        #pragma unroll 4
        for(int j=0;j<Q;++j) {
            double x=0.;
            #pragma unroll
            for(int c=0;c<4;++c) x+=m[(11+c)*Q+j]*sum[c];
            v[j]+=x;
        }
    }
};
