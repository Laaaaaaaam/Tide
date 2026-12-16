#pragma once
#include "panels.cuh"
namespace tide {
// Prompt width and speculative width are independent. Only proposals need
// rollback journals, and there are never more than three guesses.
constexpr int Width=8,VerifyWidth=4;
constexpr int D=2048, H=4*D, R=256, E=256, K=8, F=512, V=248320;
constexpr int Q=16, KV=2, HD=256, HK=16, HV=32, S=128;
constexpr int LayerCount=40, Channels=8192, StateWords=HV*S*S, ConvWords=3*Channels;
constexpr int GDNWords=StateWords+ConvWords, PleWords=9*H, RnnWords=30*GDNWords+PleWords;
constexpr int IndexWidth=128, AttentionBudget=2048, MaxAttended=AttentionBudget+3;
constexpr int GUStride=557056, DownStride=589824, ExpertBytes=GUStride*2+DownStride;
constexpr float eps=1.0e-6f;
struct HC {
    const float* gamma=nullptr;
    Mat reduce,restore,inject;
};
struct Delta {
    Mat qkv,alpha,beta,z,out;
    const float *a=nullptr,*bias=nullptr,*conv=nullptr,*gamma=nullptr;
};
struct Attention {
    Mat q,k,v,out,iq,ik;
    const float *qn=nullptr,*kn=nullptr,*iqn=nullptr,*ikn=nullptr;
};
struct PLE {
    Mat k,v;
    const float *kn=nullptr,*qn=nullptr,*cn=nullptr;
    const __half* conv=nullptr;
};
struct Experts {
    Mat router,sg,su,sd,ss;
    Bytes gate=nullptr,up=nullptr,down=nullptr;
};
struct Block {
    HC pre,post;
    Delta recurrent;
    Attention att;
    Experts moe;
};
struct Route {
    int id[K];
    float coeff[K];
};
struct Scratch {
    Panels panels;
    float *norm,*small,*inj,*in,*out;
    float *a,*b,*c,*z,*ax,*bx,*shared,*routed,*dots,*idx,*pool_score;
    int* selected;
    Route* route;
    Bytes* banks;
    Storage<float> arena;
    Storage<__half> compact;
    Storage<int> ints;
    Storage<Route> choices;
    Storage<Bytes> table;
    explicit Scratch(int limit,bool mapped=false){
        if(mapped)compact.alloc(size_t(MaxAttended)*2*KV*HD);
        int total=0;
        auto bind=[&](float*& v,int n){v=arena.p?arena.p+total:nullptr;total+=n;};
        auto assign=[&](){
            total=0;bind(norm,H);bind(small,R);bind(inj,4);
            bind(in,D);bind(out,D);bind(a,H);bind(b,H);bind(c,H);bind(z,H);bind(ax,E);bind(bx,E);
            bind(shared,D);bind(routed,K*D);bind(dots,Q*MaxAttended);
            bind(idx,640);bind(pool_score,(limit+3)/4);
        };
        assign();arena.alloc(total);assign();
        ints.alloc(AttentionBudget/4);selected=ints;
        choices.alloc(1);route=choices;table.alloc(K*3);banks=table;
    }
};
__global__ void rms(const float* x,const float* weight,float* y,int n,int groups){
    int b=blockIdx.x;
    auto a=x+b*n;
    auto w=weight+(b%groups)*n;
    float s=0;
    for(int j=threadIdx.x;j<n;j+=256)s=fmaf(a[j],a[j],s);
    float inv=rsqrtf(group_sum<256>(s)/n+eps);
    for(int j=threadIdx.x;j<n;j+=256)y[b*n+j]=a[j]*inv*w[j];
}
__global__ void scaled_swish(float* x){
    int j=threadIdx.x+blockIdx.x*R;
    x[j]=swish(x[j]*.25f);
}
__global__ void combine_gate(const float* x,const float* mask,float* contracted){
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    x+=blockIdx.y*H;mask+=blockIdx.y*H;contracted+=blockIdx.y*D;
    float v=0;
    #pragma unroll
    for(int i=0;i<4;++i)v=fmaf(x[i*D+j],sig(mask[i*D+j]),v);
    contracted[j]=v*.25f;
}
__global__ void inject(float* hc,const float* delta,const float* gain){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    hc[i]=fmaf(2.f*sig(gain[i/D]*.25f),delta[i%D+(i/H)*D],hc[i]);
}
// Lift the four independent maps back into a single residual channel.
// One block owns one output coordinate and computes its four branch gates.
// A shared array of at most 128 bytes replaces the H x live mask tensor.
template<int T,int Max>
__global__ void lift4(Bytes data,size_t stride,int live,const float* small,const float* norm,float* x){
    int d=blockIdx.x,branch=threadIdx.x/32,lane=threadIdx.x&31;
    __shared__ float partial[4][Max];
    float sums[Max]={};
    data+=(branch*D+d)*stride;
    #pragma unroll
    for(int base=0;base<R;base+=Codec<T>::n,data+=Codec<T>::bytes){
        #pragma unroll
        for(int k=0;k<Codec<T>::n;k+=32){
            float w=decoded<T>(data,k+lane);
            #pragma unroll
            for(int j=0;j<Max;++j)if(j<live)
                sums[j]=fmaf(w,small[j*R+base+k+lane],sums[j]);
        }
    }
    #pragma unroll
    for(int j=0;j<Max;++j)if(j<live){
        float v=warp_sum(sums[j]);
        if(!lane)partial[branch][j]=v;
    }
    __syncthreads();
    int row=threadIdx.x;
    if(row<live){
        float total=0;
        #pragma unroll
        for(int i=0;i<4;++i)total=fmaf(norm[row*H+i*D+d],sig(partial[i][row]),total);
        x[row*D+d]=total*.25f;
    }
}
inline bool lift(Stream q,Panels& plan,const Mat& restore,const float* small,const float* norm,float* x,int live){
    if(!plan.enabled)return false;
    int type=restore.type;
    if(type!=0&&type!=8&&type!=13&&type!=14&&type!=30)return false;
    require(restore.cols==R&&restore.rows==H&&live>=1&&live<=Width,"four-channel projection size");
    format(type,[&](auto tag){
        constexpr int T=decltype(tag)::value;
        if constexpr(T==0||T==8||T==13||T==14||T==30){
            if(live==1)lift4<T,1><<<D,128,0,q>>>(restore.data,restore.stride,live,small,norm,x);
            else if(live<=4)lift4<T,4><<<D,128,0,q>>>(restore.data,restore.stride,live,small,norm,x);
            else lift4<T,8><<<D,128,0,q>>>(restore.data,restore.stride,live,small,norm,x);
        }
    });
    ++plan.lifts;return true;
}
// Stay bit-identical to separate injection and 256-thread RMS. Each
// thread still contributes its own eight terms, in the original order.
__global__ void add_and_norm(float* hc,const float* delta,const float* gain,const float* gamma,float* norm){
    int b=blockIdx.x;
    float scale=2.f*sig(gain[b]*.25f);
    hc+=b*D;norm+=b*D;delta+=(b/4)*D;gamma+=(b%4)*D;
    float local[D/256],s=0;
    #pragma unroll
    for(int t=0;t<D/256;++t){
        int j=threadIdx.x+256*t;
        float a=fmaf(scale,delta[j],hc[j]);
        hc[j]=local[t]=a;s=fmaf(a,a,s);
    }
    float inv=rsqrtf(group_sum<256>(s)/D+eps);
    #pragma unroll
    for(int t=0;t<D/256;++t){
        int j=threadIdx.x+256*t;
        norm[j]=local[t]*inv*gamma[j];
    }
}
inline void collapse(Stream q,const HC& w,const float* hc,Scratch& t,bool ready=false){
    if(!ready)rms<<<4,256,0,q>>>(hc,w.gamma,t.norm,D,4);
    if(!t.panels.branch(q,t.norm,1,w.reduce,t.small,w.inject,t.inj,{},nullptr,true)){
        mv(q,w.reduce,t.norm,t.small);
        scaled_swish<<<1,R,0,q>>>(t.small);
        if(w.inject.data)mv(q,w.inject,t.norm,t.inj);
    }
    if(!lift(q,t.panels,w.restore,t.small,t.norm,t.in,1)){
        // A is dead after contract input normalization until the next projection.
        mv(q,w.restore,t.small,t.a);
        combine_gate<<<D/256,256,0,q>>>(t.norm,t.a,t.in);
    }
}
inline void scatter(Stream q,float* hc,Scratch& t){
    inject<<<H/256,256,0,q>>>(hc,t.out,t.inj);
}
inline void residual_contract(Stream q,const HC& next,float* hc,Scratch& t){
    if(t.panels.enabled){
        add_and_norm<<<4,256,0,q>>>(hc,t.out,t.inj,next.gamma,t.norm);
        ++t.panels.residual_norms;
    }else scatter(q,hc,t);
    collapse(q,next,hc,t,t.panels.enabled);
}
__global__ void ple_mix(const float* key,const float* query,const float* value,float* gated){
    int b=blockIdx.x;float inner=0;
    for(int j=threadIdx.x;j<D;j+=256)inner=fmaf(key[b*D+j],query[b*D+j],inner);
    float u=group_sum<256>(inner)*rsqrtf(float(D));
    float scale=u==0?.5f:sig(copysignf(sqrtf(fmaxf(fabsf(u),eps)),u));
    for(int j=threadIdx.x;j<D;j+=256)gated[b*D+j]=value[j]*scale;
}
__global__ void ple_apply(float* hc,const float* norm,const float* gated,const __half* coeff,float* history,int step){
    int c=blockIdx.x*blockDim.x+threadIdx.x;
    float v=norm[c]*__half2float(coeff[c*4+3]);
    #pragma unroll
    for(int k=0;k<3;++k)v=fmaf(history[((step+3*k)%9)*H+c],__half2float(coeff[c*4+k]),v);
    history[(step%9)*H+c]=norm[c];hc[c]+=gated[c]+swish(v);
}
inline void ngrams(Stream q,const PLE& w,Bytes rows,int step,float* hc,float* history,Scratch& t){
    gather(q,rows,20,D,t.in);
    if(!t.panels.branch(q,t.in,1,w.k,t.a,w.v,t.b)){
        mv(q,w.k,t.in,t.a);mv(q,w.v,t.in,t.b);
    }
    rms<<<4,256,0,q>>>(t.a,w.kn,t.c,D,4);
    rms<<<4,256,0,q>>>(hc,w.qn,t.norm,D,4);
    ple_mix<<<4,256,0,q>>>(t.c,t.norm,t.b,t.z);
    rms<<<4,256,0,q>>>(t.z,w.cn,t.norm,D,4);
    ple_apply<<<H/256,256,0,q>>>(hc,t.norm,t.z,w.conv,history,step);
}
__global__ void delta_conv(const float* x,const float* coeff,float* history,int step,float* out){
    int c=blockIdx.x*S+threadIdx.x;
    float raw=x[c];float y=raw*coeff[4*c+3];
    #pragma unroll
    for(int j=0;j<3;++j)y=fmaf(history[((step+j)%3)*Channels+c],coeff[4*c+j],y);
    history[(step%3)*Channels+c]=raw;
    y=swish(y);
    if(blockIdx.x<2*HK)y*=rsqrtf(group_sum<S>(y*y)+eps);
    out[c]=y;
}
__global__ void rates(float* alpha,float* beta,const float* decay,const float* bias){
    int h=threadIdx.x;alpha+=blockIdx.x*HV;beta+=blockIdx.x*HV;
    float x=alpha[h]+bias[h];
    float sp=fmaxf(x,0.f)+log1pf(expf(-fabsf(x)));
    alpha[h]=expf(decay[h]*sp);beta[h]=sig(beta[h]);
}
__global__ void evolve(const float* packed,const float* alpha,const float* beta,float* state,float* y){
    // GGUF's value channels use tiled head order, unlike the unconverted checkpoint.
    int lane=threadIdx.x&31, r=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    int h=r/S; const float* q=packed+(h%HK)*S;
    const float* k=q+HK*S;
    float* line=state+r*S;
    float a=alpha[h], dot=0;
    float mem[4];
    #pragma unroll
    for(int i=0;i<4;++i){
        int j=i*32+lane; mem[i]=line[j]*a;dot=fmaf(k[j],mem[i],dot);
    }
    dot=warp_sum(dot);
    float err=(packed[2*HK*S+r]-TIDE_FROM(dot,0))*beta[h];
    float next=0;
    #pragma unroll
    for(int i=0;i<4;++i){
        int j=i*32+lane;
        float value=fmaf(k[j],err,mem[i]);line[j]=value;next=fmaf(q[j],value,next);
    }
    next=warp_sum(next);
    if(!lane)y[r]=next*rsqrtf(float(S));
}
__global__ void gated_rms(const float* y,const float* z,const float* gamma,float* dest){
    int j=threadIdx.x,i=blockIdx.x*S+j;
    float v=y[i],inv=rsqrtf(group_sum<S>(v*v)/S+eps);
    dest[i]=v*inv*gamma[j]*sig(z[i]);
}
inline void recurrent(Stream q,const Delta& w,float* memory,int step,Scratch& t){
    if(!t.panels.branch(q,t.in,1,w.qkv,t.a,w.z,t.z)){
        mv(q,w.qkv,t.in,t.a);mv(q,w.z,t.in,t.z);
    }
    if(!t.panels.branch(q,t.in,1,w.alpha,t.ax,w.beta,t.bx)){
        mv(q,w.alpha,t.in,t.ax);mv(q,w.beta,t.in,t.bx);
    }
    rates<<<1,HV,0,q>>>(t.ax,t.bx,w.a,w.bias);
    delta_conv<<<Channels/S,S,0,q>>>(t.a,w.conv,memory+StateWords,step,t.b);
    evolve<<<HV*S/4,128,0,q>>>(t.b,t.ax,t.bx,memory,t.c);
    gated_rms<<<HV,S,0,q>>>(t.c,t.z,w.gamma,t.a);mv(q,w.out,t.a,t.out);
}
__global__ void merge_input(float* hc,const float* h,const float* e){
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    hc[j]=h[j]+e[(j/H)*D+j%D];
}
} // namespace tide