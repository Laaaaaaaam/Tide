#pragma once
#include "gpu.cuh"
namespace tide {
// An interval has its own weight stride and unpadded output. Existing GGUF
// views need no intermediate concatenation or descriptor uploads.
struct Fan {
    Bytes data;
    float* out;
    size_t stride;
    int rows;
};
inline Fan fan(Mat m,float* out){return Fan{m.data,out,m.stride,m.rows};}
template<int T,int Max>
__global__ void fan_out(int cols,int live,const float* x,Fan a,Fan b,Fan c,bool shape_first){
    int row=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    bool scale=shape_first&&row<a.rows;
    if(row>=a.rows){
        row-=a.rows;a=b;
        if(row>=a.rows){row-=a.rows;a=c;}
    }
    if(row>=a.rows)return;
    int lane=threadIdx.x&31;
    Bytes at=a.data+row*a.stride;
    float accum[Max]={};
    // Keep the reference FMA order, including a row boundary inside a block.
    for(int base=0;base<cols;base+=Codec<T>::n,at+=Codec<T>::bytes){
        #pragma unroll
        for(int k=0;k<Codec<T>::n;k+=32){
            float weight=decoded<T>(at,k+lane);
            #pragma unroll
            for(int j=0;j<Max;++j)if(j<live)
                accum[j]=fmaf(weight,x[j*cols+base+k+lane],accum[j]);
        }
    }
    #pragma unroll
    for(int j=0;j<Max;++j)if(j<live){
        float y=warp_sum(accum[j]);
        if(!lane)a.out[j*a.rows+row]=scale?swish(y*.25f):y;
    }
}
// One input read serves both matrices; the two scalars meet in a register.
// Indexed MTP rows use pointers selected by the router on device.
template<int T,int Max,bool Indexed>
__global__ void coupled(int cols,int rows,int live,const float* x,float* y,Bytes left,Bytes right,
                        size_t pitch,size_t step,Bytes const* books){
    int row=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if(row>=rows)return;
    if constexpr(Indexed){
        left=books[blockIdx.y];right=books[gridDim.y+blockIdx.y];
        y+=blockIdx.y*rows;
    }
    int lane=threadIdx.x&31;
    left+=row*pitch;right+=row*step;
    float down[Max]={},up[Max]={};
    for(int base=0;base<cols;base+=Codec<T>::n,left+=Codec<T>::bytes,right+=Codec<T>::bytes){
        #pragma unroll
        for(int k=0;k<Codec<T>::n;k+=32){
            float u=decoded<T>(left,k+lane),v=decoded<T>(right,k+lane);
            #pragma unroll
            for(int j=0;j<Max;++j)if(j<live){
                float input=x[j*cols+base+k+lane];
                down[j]=fmaf(u,input,down[j]);up[j]=fmaf(v,input,up[j]);
            }
        }
    }
    #pragma unroll
    for(int j=0;j<Max;++j)if(j<live){
        float value=swish(warp_sum(down[j]))*warp_sum(up[j]);
        if(!lane)y[j*rows+row]=value;
    }
}
struct Panels {
    bool enabled=true;
    U64 calls=0,saved=0,combined=0;
    U64 lifts=0,residual_norms=0,expert_joins=0;
    static bool compatible(Mat first,Mat next){
        return first.data&&next.data&&first.type==next.type&&first.cols==next.cols&&first.rows>0&&next.rows>0;
    }
    bool branch(Stream q,const float* x,int live,Mat a,float* y,Mat b,float* z,
                Mat c=Mat{},float* w=nullptr,bool shape_first=false){
        if(!enabled||!compatible(a,b)||(c.data&&!compatible(a,c)))return false;
        require(live>=1&&live<=8&&x&&y&&z&&bool(c.data)==bool(w),"invalid panel layout");
        if(a.type!=0&&a.type!=8&&a.type!=13&&a.type!=30)return false;
        int count=a.rows+b.rows+c.rows;
        format(a.type,[&](auto tag){
            constexpr int T=decltype(tag)::value;
            if constexpr(T==0||T==8||T==13||T==30){
                if(live==1)fan_out<T,1><<<(count+3)/4,128,0,q>>>(a.cols,live,x,fan(a,y),fan(b,z),fan(c,w),shape_first);
                else if(live>4)fan_out<T,8><<<(count+3)/4,128,0,q>>>(a.cols,live,x,fan(a,y),fan(b,z),fan(c,w),shape_first);
                else fan_out<T,4><<<(count+3)/4,128,0,q>>>(a.cols,live,x,fan(a,y),fan(b,z),fan(c,w),shape_first);
            }
        });
        ++calls;saved+=1+int(c.data!=nullptr)+int(shape_first);return true;
    }
    bool gate(Stream q,const float* x,int live,Mat a,Mat b,float* y){
        if(!enabled||!compatible(a,b)||a.rows!=b.rows||(a.type!=8&&a.type!=13&&a.type!=30))return false;
        require(live>=1&&live<=8&&x&&y,"invalid gated panel");
        format(a.type,[&](auto tag){
            constexpr int T=decltype(tag)::value;
            if constexpr(T==8||T==13||T==30){
                if(live==1)coupled<T,1,false><<<(a.rows+3)/4,128,0,q>>>(a.cols,a.rows,live,x,y,a.data,b.data,a.stride,b.stride,nullptr);
                else if(live>4)coupled<T,8,false><<<(a.rows+3)/4,128,0,q>>>(a.cols,a.rows,live,x,y,a.data,b.data,a.stride,b.stride,nullptr);
                else coupled<T,4,false><<<(a.rows+3)/4,128,0,q>>>(a.cols,a.rows,live,x,y,a.data,b.data,a.stride,b.stride,nullptr);
            }
        });
        ++combined;saved+=2;return true;
    }
    template<int T> bool auxiliary(Stream q,Bytes const* banks,int count,int cols,int rows,const float* x,float* y){
        if(!enabled)return false;
        static_assert(T==8||T==13,"auxiliary formats");
        require(banks&&count>0&&cols>0&&rows>0&&x&&y&&cols%Codec<T>::n==0,"invalid auxiliary panel");
        size_t pitch=cols/Codec<T>::n*Codec<T>::bytes;
        coupled<T,1,true><<<dim3((rows+3)/4,count),128,0,q>>>(cols,rows,1,x,y,nullptr,nullptr,pitch,pitch,banks);
        ++combined;saved+=2;return true;
    }
};
} // namespace tide