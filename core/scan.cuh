#pragma once
#include "mix.cuh"
namespace tide {
// One lane owns one convolution channel across the entire microtile. The
// three prior samples stay in registers. Save exact ring snapshots only for
// candidate boundaries at which the verifier may need to rewind.
template<bool Save>
__global__ void conv_scan(const float* x,const float* coeff,float* active,int step,int n,
                          float* out,float* journal,int stride){
    int c=blockIdx.x*S+threadIdx.x;
    float h0=active[c],h1=active[Channels+c],h2=active[2*Channels+c];
    int phase=step%3;
    for(int token=0;token<n;++token){
        float raw=x[token*Channels+c];
        float a=phase==0?h0:phase==1?h1:h2;
        float b=phase==0?h1:phase==1?h2:h0;
        float d=phase==0?h2:phase==1?h0:h1;
        float value=raw*coeff[4*c+3];
        value=fmaf(a,coeff[4*c],value);
        value=fmaf(b,coeff[4*c+1],value);
        value=fmaf(d,coeff[4*c+2],value);
        if(phase==0)h0=raw;else if(phase==1)h1=raw;else h2=raw;
        if constexpr(Save)if(token+1<n){
            float* snap=journal+size_t(token)*stride+c;
            snap[0]=h0;snap[Channels]=h1;snap[2*Channels]=h2;
        }
        value=swish(value);
        if(blockIdx.x<2*HK)value*=rsqrtf(group_sum<S>(value*value)+eps);
        out[token*Channels+c]=value;
        phase=phase==2?0:phase+1;
    }
    active[c]=h0;active[Channels+c]=h1;active[2*Channels+c]=h2;
}
// Each lane retains four state coordinates. No inversion of the decay, no
// FP16 compression, and no reordering of the per-row Q/K dot products.
template<bool Save>
__global__ void evolve_scan(const float* inputs,const float* alpha,const float* beta,float* state,
                            int n,float* output,float* journal,int stride){
    int lane=threadIdx.x&31,row=(blockIdx.x*blockDim.x+threadIdx.x)/32,head=row/S;
    float* line=state+row*S;
    float mem[4];
    #pragma unroll
    for(int i=0;i<4;++i)mem[i]=line[i*32+lane];
    for(int token=0;token<n;++token){
        auto packed=inputs+token*Channels;
        auto q=packed+(head%HK)*S;auto k=q+HK*S;
        float decay=alpha[token*HV+head],dot=0;
        #pragma unroll
        for(int i=0;i<4;++i){
            int col=i*32+lane;
            mem[i]*=decay;dot=fmaf(k[col],mem[i],dot);
        }
        dot=warp_sum(dot);
        float err=(packed[2*HK*S+row]-TIDE_FROM(dot,0))*beta[token*HV+head];
        float z=0;
        #pragma unroll
        for(int i=0;i<4;++i){
            int col=i*32+lane;
            mem[i]=fmaf(k[col],err,mem[i]);
            if constexpr(Save)if(token+1<n)journal[size_t(token)*stride+row*S+col]=mem[i];
            z=fmaf(q[col],mem[i],z);
        }
        z=warp_sum(z);
        if(!lane)output[token*HV*S+row]=z*rsqrtf(float(S));
    }
    #pragma unroll
    for(int i=0;i<4;++i)line[i*32+lane]=mem[i];
}
template<bool Save>
inline void gdn_run(Stream q,const float* projected,const float* conv,const float* alpha,const float* beta,
                    float* memory,int pos,int n,float* packed,float* result,float* snapshots,int stride){
    require(n>=1&&n<=Width&&pos>=0&&(!Save||(n<=VerifyWidth&&snapshots&&stride>=GDNWords)),"scan arguments");
    conv_scan<Save><<<Channels/S,S,0,q>>>(projected,conv,memory+StateWords,pos,n,packed,
                                          Save?snapshots+StateWords:nullptr,stride);
    evolve_scan<Save><<<HV*S/4,128,0,q>>>(packed,alpha,beta,memory,n,result,snapshots,stride);
}
} // namespace tide