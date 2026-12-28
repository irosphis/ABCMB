// One W-transformed Rodas5P trial of y' = A(t)y. See NOTICE.txt for
// coefficient provenance. The inverse at the left endpoint is shared
// by all eight stages and every sensitivity direction.
struct RosenbrockStep {
    double k[NC][8];

    __device__ __forceinline__ double advance(
        Work& w, const BackgroundInput& bg, const double* y, double* result,
        double t, double dt, double wt, double dw, double atol, double rtol
    ) {
        const double wave=bg.k, scale=GAMMA*dt;
        const int th=threadIdx.x;
        WarpFactors local;
        assemble_stage(w,bg,t,wt,scale,local);
        if (th<76) {
            int channel=th/19, j=feedback_row(th%19);
            w.leading[th]=w.node[(7+channel)*N+j];
        }
        if (NC>1) {
            // direction() needs the initial physical matrix, not the inverse.
            for (int j=th;j<11*N;j+=WIDTH) w.left_node[j]=w.node[j];
            for (int j=th;j<NC*STRIDE;j+=WIDTH) w.left_coeff[j]=w.coeff[j];
        }
        __syncthreads();
        double tendency[NC],base[NC];
        tendency[0]=direction(w,wave,t>bg.cut,NC,y[0],0.);
        #pragma unroll
        for(int c=1;c<NC;++c)
            tendency[c]=mixed_tendency(w,bg,t,wt,c,y[0],y[c]);
        #pragma unroll
        for(int c=0;c<NC;++c) base[c]=y[c];

        #pragma unroll
        for (int s=0;s<8;++s) {
            const double node=t+dt*R_TIME[s];
            if (s>0 && s<6) {
                assemble(w,bg,node,wt+dw*R_TIME[s],0.);
                #pragma unroll
                for(int c=0;c<NC;++c) {
                    base[c]=y[c];
                    #pragma unroll
                    for(int j=0;j<5;++j) if (j<s) base[c]+=R_A[8*s+j]*k[c][j];
                }
            }
            if (s>=6) {
                #pragma unroll
                for(int c=0;c<NC;++c) base[c]+=k[c][s-1];
            }
            double rhs=evaluate(w,wave,base[0])+dt*R_D[s]*tendency[0];
            double sum=0.;
            #pragma unroll
            for(int j=0;j<7;++j) if (j<s) sum+=R_C[8*s+j]*k[0][j];
            k[0][s]=warp_solve(w.node,scale*rhs+GAMMA*sum,w.scratch,local,w.leading);

            // Differentiate M k = r as M dk = dr + gamma d(h A0) k.
            // Use the primal equation to combine the two d(h) terms.
            #pragma unroll
            for(int c=1;c<NC;++c) {
                double dh=ALIGN_EVENTS?bg.step[c]:dw*bg.dstart[c];
                double field;
                if (s==0) {
                    field=direction(w,wave,t>bg.cut,c,base[0]+k[0][s],base[c]);
                } else {
                    field=direction(w,wave,node>bg.cut,c,base[0],base[c]);
                    field+=direction(w,wave,t>bg.cut,c,k[0][s],0.,true);
                }
                field+=R_D[s]*(dt*tendency[c]+dh*tendency[0]);
                double dsum=0.;
                #pragma unroll
                for(int j=0;j<7;++j) if (j<s) dsum+=R_C[8*s+j]*k[c][j];
                double dr=scale*field+GAMMA*dsum+(dh/dt)*(k[0][s]-GAMMA*sum);
                k[c][s]=warp_solve(w.node,dr,w.scratch,local,w.leading);
            }
        }
        #pragma unroll
        for(int c=0;c<NC;++c) result[c]=base[c]+k[c][7];
        return fabs(k[0][7])/(atol+rtol*fmax(fabs(y[0]),fabs(result[0])));
    }

    __device__ __forceinline__ double extension(
        int col,double x,double y,double end,double& derivative
    ) const {
        double a=0.,b=0.,c=0.;
        #pragma unroll
        for(int j=0;j<8;++j) {
            a+=R_DENSE[j]*k[col][j];
            b+=R_DENSE[8+j]*k[col][j];
            c+=R_DENSE[16+j]*k[col][j];
        }
        double u=a+x*(b+x*c);
        if (col==0) derivative=end-y+(1.-2.*x)*u+x*(1.-x)*(b+2.*x*c);
        return (1.-x)*y+x*(end+(1.-x)*u);
    }
};
