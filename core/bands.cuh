#pragma once
#include "mix.cuh"
#include "dispatch.hpp"
namespace tide {
template<int N,bool Pair>
DEV void broadcast(const Band& work,int row,const float* input,float* result){
    constexpr int cols=Pair?D:F,rows=Pair?F:D,ty=Pair?23:12;
    constexpr int step=Pair?(GUStride/F):(DownStride/D);
    static_assert(cols==Codec<ty>::n*(step/Codec<ty>::bytes),"expert stride");
    int lane=threadIdx.x&31;
    Bytes data=work.data+(Pair?0:2*GUStride)+row*step;
    float a[N]={};[[maybe_unused]] float b[N]={};
    const float* src[N];
    #pragma unroll
    for(int j=0;j<N;++j)src[j]=input+(Pair?work.slot[j]/K:work.slot[j])*cols;
    // Each packed weight is decoded just once, and FMA/reduction order within
    // a dot product is identical to the one-row kernels.
    for(int base=0;base<cols;base+=Codec<ty>::n,data+=Codec<ty>::bytes){
        #pragma unroll
        for(int k=0;k<Codec<ty>::n;k+=32){
            float u=decoded<ty>(data,k+lane);[[maybe_unused]] float v=0.f;
            if constexpr(Pair)v=decoded<ty>(data+GUStride,k+lane);
            #pragma unroll
            for(int j=0;j<N;++j){
                float x=src[j][base+k+lane];
                a[j]=fmaf(u,x,a[j]);
                if constexpr(Pair)b[j]=fmaf(v,x,b[j]);
            }
        }
    }
    #pragma unroll
    for(int j=0;j<N;++j){
        float y=warp_sum(a[j]);
        if constexpr(Pair)y=swish(y)*warp_sum(b[j]);
        if(!lane)result[work.slot[j]*rows+row]=y;
    }
}
// Decode-only fast path. The router has already selected the exact IDs.
// The high bits are a checked one-based address-table index, never a guess.
// A zero tag returns uniformly across the CTA before any matrix loads.
template<bool Pair>
__global__ void resident_dot(const Route* picks,Bytes const* addresses,int active,const float* input,float* result){
    int rank=blockIdx.y,site=picks->id[rank]>>8;
    if(site<=0||site>active)return;
    int row=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    const Band b{addresses[site-1],1,{static_cast<unsigned char>(rank)}};
    broadcast<1,Pair>(b,row,input,result);
}
inline void issue_resident(Stream q,const Route* picks,Bytes const* addresses,int active,
                           const float* x,float* act,float* out){
    resident_dot<true><<<dim3(F/4,K),128,0,q>>>(picks,addresses,active,x,act);
    resident_dot<false><<<dim3(D/4,K),128,0,q>>>(picks,addresses,active,act,out);
}
template<bool Pair> __global__ void band_run(const Band* plan,const float* input,float* result,Site* directory){
    const Band& group=plan[blockIdx.y];int row=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    // A frame marks its entire top-k union before any admission. No two
    // admissions can evict one another or invalidate a resident consumer.
    // Writes are disjoint; the next router runs later in this same stream.
    if constexpr(Pair){
        if(directory&&!threadIdx.x&&!blockIdx.x)publish_change(directory,group.change);
    }
    switch(group.used){
        case 1:broadcast<1,Pair>(group,row,input,result);break;
        case 2:broadcast<2,Pair>(group,row,input,result);break;
        case 3:broadcast<3,Pair>(group,row,input,result);break;
        case 4:broadcast<4,Pair>(group,row,input,result);break;
        case 5:broadcast<5,Pair>(group,row,input,result);break;
        case 6:broadcast<6,Pair>(group,row,input,result);break;
        case 7:broadcast<7,Pair>(group,row,input,result);break;
        case 8:broadcast<8,Pair>(group,row,input,result);break;
    }
}
inline void run_bands(Stream q,const Band* first,int count,const float* x,float* act,float* out,Site* directory=nullptr){
    if(!count)return;
    band_run<true><<<dim3(F/4,count),128,0,q>>>(first,x,act,directory);
    band_run<false><<<dim3(D/4,count),128,0,q>>>(first,act,out,nullptr);
}
} // namespace tide