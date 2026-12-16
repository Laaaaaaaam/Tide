#pragma once
#include "attention.cuh"
namespace tide {
// Short all-device attention. Every row has its own causal frontier; append
// all rows in one grid, then launch one score and one value grid per tile.
// No logits are live yet: callers lend the vocabulary workspace for scores.
static_assert(VerifyWidth*V>=Width*Q*AttentionBudget,"short attention workspace");
__global__ void stripe_lines(const float* raw,const float* k,const float* v,const float* qn,const float* kn,
                             float* rotated,const Address* pages,int base){
    int head=blockIdx.x,j=blockIdx.y,pos=base+j;
    if(head<Q){
        rotated[(j*Q+head)*HD+threadIdx.x]=norm_rotate<HD>(raw+(j*Q+head)*2*HD,qn,pos);
    }else{
        auto line=pages[pos/PageCells].kv+(pos%PageCells)*RowWidth;
        store_line(k+j*KV*HD,v+j*KV*HD,kn,line,pos,head-Q);
    }
}
template<int Heads,int Max>
__global__ void stripe_scores(const float* queries,const Address* pages,float* scores,int base,int live){
    static_assert((Q/KV)%Heads==0,"head group crosses K/V owner");
    int row=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x&31,first=blockIdx.y*Heads;
    if(row>=base+live)return;
    auto key=kv_line(pages,row)+(first/(Q/KV))*HD;
    float dots[Max][Heads]={};
    #pragma unroll
    for(int k=0;k<HD/32;++k){
        int i=32*k+lane;
        float value=__half2float(key[i]);
        #pragma unroll
        for(int j=0;j<Max;++j)if(j<live&&row<=base+j){
            #pragma unroll
            for(int h=0;h<Heads;++h)dots[j][h]=fmaf(queries[(j*Q+first+h)*HD+i],value,dots[j][h]);
        }
    }
    #pragma unroll
    for(int j=0;j<Max;++j)if(j<live&&row<=base+j){
        #pragma unroll
        for(int h=0;h<Heads;++h){
            float value=warp_sum(dots[j][h]);
            if(!lane)scores[(j*Q+first+h)*AttentionBudget+row]=value*(1.f/16.f);
        }
    }
}
__global__ void stripe_values(const float* scores,const Address* pages,const float* raw,float* result,int base){
    // Dense rows before the sparse cutoff are contiguous within each page.
    // Iterate directly, without a 2051-entry shared row-pointer table.
    __shared__ float weights[AttentionBudget];
    int head=blockIdx.x,j=blockIdx.y,lane=threadIdx.x,count=base+j+1;
    int channel=j*Q+head;
    scores+=channel*AttentionBudget;
    float peak=-__int_as_float(0x7f800000);
    for(int i=lane;i<count;i+=HD)peak=fmaxf(peak,scores[i]);
    peak=block_max<HD>(peak);
    float denom=0;
    for(int i=lane;i<count;i+=HD){
        float w=expf(scores[i]-peak);weights[i]=w;denom+=w;
    }
    denom=group_sum<HD>(denom);
    float y=0;
    for(int start=0;start<count;start+=PageCells){
        auto v=pages[start/PageCells].kv+(KV+head/(Q/KV))*HD+lane;
        int span=(count-start<PageCells)?count-start:PageCells;
        for(int i=0;i<span;++i)y=fmaf(weights[start+i],__half2float(v[i*RowWidth]),y);
    }
    result[channel*HD+lane]=y/denom*sig(raw[(2*channel+1)*HD+lane]);
}
inline void dense_stripe(Stream q,const Memory& mem,int base,int n,const float* raw,const float* keys,
                         const float* values,const float* qn,const float* kn,float* result,float* score_space){
    require(n>=2&&n<=Width&&base>=0&&base+n<=AttentionBudget&&!mem.remote_pages&&
            size_t(base+n)<=mem.owned.size()*PageCells,"invalid dense attention stripe");
    stripe_lines<<<dim3(Q+KV,n),HD,0,q>>>(raw,keys,values,qn,kn,result,mem.directory,base);
    int blocks=(base+n+3)/4;
    if(n>VerifyWidth){
        // At most sixteen independent accumulators per lane, even at eight rows.
        if(base+n>=256)stripe_scores<2,8><<<dim3(blocks,Q/2),128,0,q>>>(result,mem.directory,score_space,base,n);
        else stripe_scores<1,8><<<dim3(blocks,Q),128,0,q>>>(result,mem.directory,score_space,base,n);
    }else{
        if(base+n>=256)stripe_scores<4,4><<<dim3(blocks,Q/4),128,0,q>>>(result,mem.directory,score_space,base,n);
        else stripe_scores<1,4><<<dim3(blocks,Q),128,0,q>>>(result,mem.directory,score_space,base,n);
    }
    stripe_values<<<dim3(Q,n),HD,0,q>>>(score_space,mem.directory,raw,result,base);
}
} // namespace tide