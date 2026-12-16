// Single-source CUDA and HIP, explicit 32-lane logical subgroups on wave64 devices.
#pragma once
#ifdef __HIPCC__
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#define TIDE_RT(sym) hip##sym
#define TIDE_DOWN(v,n) __shfl_down((v),(n),32)
#define TIDE_FROM(v,i) __shfl((v),(i),32)
#else
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#define TIDE_RT(sym) cuda##sym
#define TIDE_DOWN(v,n) __shfl_down_sync(0xffffffffu,(v),(n),32)
#define TIDE_FROM(v,i) __shfl_sync(0xffffffffu,(v),(i),32)
#endif
#include "gguf.hpp"
#include <utility>
#include <type_traits>
#if defined(__HIP_DEVICE_COMPILE__)
#define TIDE_EXPORT extern "C"
#elif defined(_WIN32)
#define TIDE_EXPORT extern "C" __declspec(dllexport)
#else
#define TIDE_EXPORT extern "C" __attribute__((visibility("default")))
#endif
#define TIDE_GPU(op) ::tide::checked(TIDE_RT(op),__LINE__)
namespace tide {
using Stream=TIDE_RT(Stream_t);
using Event=TIDE_RT(Event_t);
using Byte=unsigned char;
struct DeviceExhausted : std::runtime_error {using std::runtime_error::runtime_error;};
inline void checked(TIDE_RT(Error_t) status,int line){
#ifdef __HIPCC__
    constexpr auto exhausted=hipErrorOutOfMemory;
#else
    constexpr auto exhausted=cudaErrorMemoryAllocation;
#endif
    if(status==exhausted)throw DeviceExhausted("GPU allocation unavailable at line "+std::to_string(line));
    if(status!=TIDE_RT(Success))throw std::runtime_error("GPU call "+std::to_string(line)+": "+TIDE_RT(GetErrorString)(status));
}
struct Queue {
    Stream q=nullptr;
    Queue(){TIDE_GPU(StreamCreateWithFlags(&q,TIDE_RT(StreamNonBlocking)));}
    ~Queue(){if(q)(void)TIDE_RT(StreamDestroy)(q);}
    Queue(const Queue&)=delete;
    Queue& operator=(const Queue&)=delete;
    void wait(){TIDE_GPU(StreamSynchronize(q));}
    operator Stream()const{return q;}
};
struct Fence {
    Event e=nullptr;
    Fence(){TIDE_GPU(EventCreateWithFlags(&e,TIDE_RT(EventDisableTiming)));}
    ~Fence(){if(e)(void)TIDE_RT(EventDestroy)(e);}
    Fence(const Fence&)=delete;
    Fence& operator=(const Fence&)=delete;
    void mark(Stream s){TIDE_GPU(EventRecord(e,s));}
    void into(Stream s){TIDE_GPU(StreamWaitEvent(s,e,0));}
    void wait(){TIDE_GPU(EventSynchronize(e));}
};
template<class T,bool Locked=false,bool Mapped=false> struct Storage {
    T* p=nullptr; size_t size=0;
    explicit Storage(size_t n=0){if(n)alloc(n);}
    Storage(const Storage&)=delete;
    Storage& operator=(const Storage&)=delete;
    Storage(Storage&& o)noexcept :p(o.p),size(o.size){o.p=nullptr;o.size=0;}
    void alloc(size_t n){
        require(n&&!p&&n<=SIZE_MAX/sizeof(T),"allocation size");
        void* x=nullptr;
        if constexpr(Locked){
#ifdef __HIPCC__
            TIDE_GPU(HostMalloc(&x,n*sizeof(T),Mapped?hipHostMallocMapped:hipHostMallocDefault));
#else
            if constexpr(Mapped){TIDE_GPU(HostAlloc(&x,n*sizeof(T),cudaHostAllocMapped));}
            else {TIDE_GPU(MallocHost(&x,n*sizeof(T)));}
#endif
        } else {TIDE_GPU(Malloc(&x,n*sizeof(T)));}
        p=static_cast<T*>(x);size=n;
    }
    void swap(Storage& rhs)noexcept{std::swap(p,rhs.p);std::swap(size,rhs.size);}
    ~Storage(){if(p){
        if constexpr(Locked){
#ifdef __HIPCC__
            (void)hipHostFree(p);
#else
            (void)cudaFreeHost(p);
#endif
        } else (void)TIDE_RT(Free)(p);
    }}
    void zero(Stream q){TIDE_GPU(MemsetAsync(p,0,sizeof(T)*size,q));}
    operator T*()const{return p;}
};
template<class T> using Host=Storage<T,true>;
inline void upload(void* dest,const void* src,size_t n,Stream q){TIDE_GPU(MemcpyAsync(dest,src,n,TIDE_RT(MemcpyHostToDevice),q));}
inline void fetch(void* dest,const void* src,size_t n,Stream q){TIDE_GPU(MemcpyAsync(dest,src,n,TIDE_RT(MemcpyDeviceToHost),q));}
inline void duplicate(void* dest,const void* src,size_t n,Stream q){TIDE_GPU(MemcpyAsync(dest,src,n,TIDE_RT(MemcpyDeviceToDevice),q));}
#define DEV __device__ __forceinline__
DEV float warp_sum(float x) {
    #pragma unroll
    for(int d=16;d>0;d/=2)x+=TIDE_DOWN(x,d);
    return x;
}
template<int N> DEV float group_sum(float x){
    __shared__ float partial[N/32];
    x=warp_sum(x);
    if(!(threadIdx.x&31))partial[threadIdx.x/32]=x;
    __syncthreads();
    if(threadIdx.x<32){
        float sum=warp_sum(threadIdx.x<N/32?partial[threadIdx.x]:0.0f);
        if(!threadIdx.x)partial[0]=sum;
    }
    __syncthreads();
    float result=partial[0];__syncthreads();return result;
}
DEV float sig(float x){return 1.f/(1.f+expf(-x));}
DEV float swish(float x){return x*sig(x);}
DEV float half_at(Bytes p){return __half2float(*reinterpret_cast<const __half*>(p));}
DEV float bf_at(Bytes p){return __uint_as_float((unsigned)*reinterpret_cast<const unsigned short*>(p)<<16);}
DEV float iq_value(int id){
    // Four packed signed bytes per constant. Keeps a data-dependent lookup off constant memory.
    unsigned word=id<8?(id<4?0xbfad9881u:0xf6eaddcfu):(id<12?0x26190d01u:0x71594535u);
    return float(static_cast<signed char>(word>>(8*(id&3))));
}
DEV int sixth(Bytes p,int g) {
    return (g<4)? (p[g]&63) : ((p[g+4]&15)|((p[g-4]>>6)<<4));
}
DEV int offset6(Bytes p,int g) {
    return (g<4)? (p[g+4]&63) : ((p[g+4]>>4)|((p[g]>>6)<<4));
}
template<int F> DEV float decoded(Bytes b,int i){
    // One block only. The direct random-access path also powers token gathers.
    if constexpr(F==0)return reinterpret_cast<const float*>(b)[i];
    if constexpr(F==1)return half_at(b+2*i);
    if constexpr(F==30)return bf_at(b+2*i);
    if constexpr(F==8)return half_at(b)*float(reinterpret_cast<const signed char*>(b+2)[i]);
    if constexpr(F==20)return half_at(b)*iq_value((b[2+i%16]>>(4*(i/16)))&15);
    [[maybe_unused]] int g=i/32,j=i&31;
    if constexpr(F==23){
        int sc=((b[4+g/2]>>(4*(g&1)))&15)|(((*reinterpret_cast<const unsigned short*>(b+2)>>(2*g))&3)<<4);
        int k=(b[8+16*g+j%16]>>(4*(j/16)))&15;
        return half_at(b)*float(sc-32)*iq_value(k);
    }
    if constexpr(F==12||F==13){
        int q=(b[(F==12?16:48)+32*(g/2)+j]>>(4*(g&1)))&15;
        if constexpr(F==13)q|=((b[16+j]>>g)&1)<<4;
        return half_at(b)*float(sixth(b+4,g)*q)-half_at(b+2)*float(offset6(b+4,g));
    }
    if constexpr(F==14){
        int a=(g/4)*64+(g&1)*32+j;
        int low=(b[a]>>((g&2)*2))&15;
        int high=(b[128+32*(g/4)+j]>>(2*(g&3)))&3;
        int sc=reinterpret_cast<const signed char*>(b+192)[i/16];
        return half_at(b+208)*float(sc*((low|(high<<4))-32));
    }
    return 0;
}
template<int F> struct Codec {
    static constexpr int n=(F==0||F==1||F==30)?32:(F==8||F==20)?32:256;
    static constexpr int bytes=F==0?128:(F==1||F==30)?64:F==8?34:F==20?18:F==12?144:F==13?176:F==14?210:136;
};
template<int F> DEV float dot_lane(Bytes row,const float* x,int n){
    int lane=threadIdx.x&31;
    float y=0.0f;
    for(int i=0;i<n;i+=Codec<F>::n,row+=Codec<F>::bytes){
        #pragma unroll
        for(int k=0;k<Codec<F>::n;k+=32)y=fmaf(decoded<F>(row,k+lane),x[i+k+lane],y);
    }
    return y;
}
struct Mat {
    Bytes data=nullptr;int type=-1,cols=0,rows=0;
    size_t stride=0;
    Mat()=default;
    Mat(Bytes p,const Tensor& a):data(p),type(a.type),cols(int(a.cols)),rows(int(a.rows)),stride(size_t(a.stride()/a.rows)){}
};
template<int F> __global__ void row_gather(Bytes p,int count,int tiles,float* out){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<count){
        float value=decoded<F>(p+Codec<F>::bytes*(i/Codec<F>::n),i%Codec<F>::n);
        for(int t=0;t<tiles;++t)out[t*count+i]=value;
    }
}
template<int F,bool Group> __global__ void project(Bytes p, size_t stride,int cols,int rows,const float* x,float* y,
        Bytes const* banks,int input_step,int y_step){
    int i=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if(i>=rows)return;
    if constexpr(Group)p=banks[blockIdx.y];
    const float* a=x+blockIdx.y*input_step;
    float v=warp_sum(dot_lane<F>(p+stride*i,a,cols));
    if(!(threadIdx.x&31))y[blockIdx.y*y_step+i]=v;
}
template<class Call> void format(int t,Call&& call){
    switch(t){
#define TIDE_CASE(F) case F: call(std::integral_constant<int,F>{});break;
        TIDE_CASE(0) TIDE_CASE(1) TIDE_CASE(8) TIDE_CASE(12) TIDE_CASE(13) TIDE_CASE(14)
        TIDE_CASE(20) TIDE_CASE(23) TIDE_CASE(30)
#undef TIDE_CASE
        default:throw std::runtime_error("unsupported codec");
    }
}
inline void gather(Stream s,Bytes p,int t,int width,float* y,int copies=1){
    format(t,[&](auto tag){row_gather<decltype(tag)::value><<<(width+255)/256,256,0,s>>>(p,width,copies,y);});
}
inline void mv(Stream s,Mat m,const float* x,float* y,int batch=1){
    format(m.type,[&](auto tag){
        project<decltype(tag)::value,false><<<dim3((m.rows+3)/4,batch),128,0,s>>>(
            m.data,m.stride,m.cols,m.rows,x,y,nullptr,m.cols,m.rows);
    });
}
template<int F> inline void expert_mv(Stream s,Bytes const* p,int n,int cols,int rows,const float* x,float* y,int step){
    project<F,true><<<dim3((rows+3)/4,n),128,0,s>>>(nullptr,cols/Codec<F>::n*Codec<F>::bytes,cols,rows,x,y,p,step,rows);
}
} // namespace tide
