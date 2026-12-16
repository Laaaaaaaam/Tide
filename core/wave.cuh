#pragma once
#include "weights.cuh"
#include "experts.cuh"
#include "scan.cuh"
#include "stripes.cuh"
namespace tide {
// Layer-major microtiles. A lane reads each packed weight once and broadcasts
// its decoded value to at most eight independent dot products in registers.
template<int T,int Max> __global__ void tile_dot(Bytes w,size_t stride,int cols,int rows,int live,const float* x,float* y){
    int r=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if(r>=rows)return;
    int lane=threadIdx.x&31;w+=r*stride;
    float acc[Max]={};
    for(int base=0;base<cols;base+=Codec<T>::n,w+=Codec<T>::bytes){
        #pragma unroll
        for(int part=0;part<Codec<T>::n;part+=32){
            float a=decoded<T>(w,part+lane);
            #pragma unroll
            for(int j=0;j<Max;++j){
                if(j<live)acc[j]=fmaf(a,x[j*cols+base+part+lane],acc[j]);
            }
        }
    }
    #pragma unroll
    for(int j=0;j<Max;++j)if(j<live){
        float value=warp_sum(acc[j]);
        if(!lane)y[j*rows+r]=value;
    }
}
inline void mm(Stream q,Mat m,const float* x,float* y,int n){
    format(m.type,[&](auto tag){
        constexpr int Code=decltype(tag)::value;
        if(n<=VerifyWidth)tile_dot<Code,VerifyWidth><<<(m.rows+3)/4,128,0,q>>>(m.data,m.stride,m.cols,m.rows,n,x,y);
        else tile_dot<Code,Width><<<(m.rows+3)/4,128,0,q>>>(m.data,m.stride,m.cols,m.rows,n,x,y);
    });
}
struct Tile {
    Panels panels;
    U64 striped_tiles=0,striped_rows=0;
    RowWindow window;
    Storage<float> arena,recall;
    Storage<Route> routes{Width};
    Storage<Byte> input{4096*Width};Host<Byte> staging{4096*Width};
    float *x,*out,*hc,*norm,*small,*inj;
    float *a,*b,*c,*z,*ga,*gb,*shared_out,*shared_gate,*moe_out,*logits;
    Tile(){
        int total=0;
        auto bind=[&](float*& p,int width){p=arena.p?arena.p+total:nullptr;total+=Width*width;};
        auto assignment=[&](){
            total=0;
            bind(x,D);bind(out,D);bind(hc,H);bind(norm,H);bind(small,R);bind(inj,4);
            bind(a,H);bind(b,H);bind(c,H);bind(z,H);bind(ga,E);bind(gb,E);
            bind(shared_out,D);bind(shared_gate,1);bind(moe_out,D*K);
            static_assert((V*VerifyWidth)%Width==0,"readout slab");
            bind(logits,V*VerifyWidth/Width);
        };
        assignment();arena.alloc(total);assignment();
        // Recurrent deltas are not safely reversible by division (decay may
        // underflow). The engine reserves only the needed journal boundaries
        // before starting a verification tile. Ordinary prefill needs none.
    }
    void journal(Stream s,float* active,int row,int offset,int count){
        require(row>=0&&offset>=0&&count>0&&offset+count<=RnnWords&&recall.size>=size_t(row+1)*RnnWords,"missing journal segment");
        duplicate(recall.p+size_t(row)*RnnWords+offset,active+offset,size_t(count)*sizeof(float),s);
    }
    void rewind(Stream s,float* active,int keep){
        require(keep>0&&recall.size>=size_t(keep)*RnnWords,"missing journal frontier");
        duplicate(active,recall.p+size_t(keep-1)*RnnWords,size_t(RnnWords)*sizeof(float),s);
    }
    void contract(Stream q,const HC& w,int n,const float* history_hc=nullptr,bool update=false){
        require(!update||!history_hc,"unexpected auxiliary expansion");
        if(update&&panels.enabled){
            add_and_norm<<<4*n,256,0,q>>>(hc,out,inj,w.gamma,norm);
            ++panels.residual_norms;
        }else{
            if(update)expand(q,n);
            rms<<<4*n,256,0,q>>>(history_hc?history_hc:hc,w.gamma,norm,D,4);
        }
        if(history_hc||!panels.branch(q,norm,n,w.reduce,small,w.inject,inj,{},nullptr,true)){
            mm(q,w.reduce,norm,small,n);
            scaled_swish<<<n,R,0,q>>>(small);
            if(!history_hc&&w.inject.data)mm(q,w.inject,norm,inj,n);
        }
        if(!lift(q,panels,w.restore,small,norm,x,n)){
            // No projection temporary A survives into this step.
            mm(q,w.restore,small,a,n);
            combine_gate<<<dim3(D/256,n),256,0,q>>>(norm,a,x);
        }
    }
    // A committed, non-predicting auxiliary row has only two stateful sinks:
    // attention K/V and QSA index history. Do not calculate a query, a weighted
    // context, an output projection, or another MoE simply to discard them.
    void history(Stream q,Future& f,Bytes packed,int format,int base,int begin,int keep,const float* prior){
        const int n=keep-begin;
        if(n<=0)return;
        require(begin>=0&&keep<=Width&&base+begin>0,"invalid auxiliary history");
        auto& w=f.block.att;auto& mem=f.kv;
        for(int j=0;j<n;++j){
            int src=j+begin;
            gather(q,packed+src*4096,format,D,a+j*D);
            duplicate(c+j*H,src?hc+(src-1)*H:prior,H*sizeof(float),q);
        }
        rms<<<n,256,0,q>>>(a,f.embedding_norm,norm,D,1);
        mm(q,f.embed,norm,b,n);
        rms<<<n,256,0,q>>>(c,f.history_norm,norm,H,1);
        for(int j=0;j<n;++j)mm(q,f.history,norm+j*H,z+j*H,4);
        merge_input<<<n*H/256,256,0,q>>>(c,z,b);
        contract(q,f.block.pre,n,c);
        if(!panels.branch(q,x,n,w.k,a,w.v,b)){mm(q,w.k,x,a,n);mm(q,w.v,x,b,n);}
        if(mem.limit>AttentionBudget)mm(q,w.ik,x,z,n);
        for(int j=0;j<n;++j){
            int tick=base+begin+j-1;
            if(mem.limit>AttentionBudget){
                duplicate(mem.tail.p+(tick&7)*IndexWidth,z+j*IndexWidth,IndexWidth*sizeof(float),q);
                if((tick&3)==3)compress_index<<<1,IndexWidth,0,q>>>(mem.tail,w.ikn,mem.pool(tick),tick);
            }
            append_line<<<KV,HD,0,q>>>(a+j*KV*HD,b+j*KV*HD,w.kn,mem.row(tick),tick);
        }
    }
    void expand(Stream q,int n){
        inject<<<n*H/256,256,0,q>>>(hc,out,inj);
    }
    void delta(Stream q,const Delta& w,int offset,float* state,int n,int pos,bool save){
        if(!panels.branch(q,x,n,w.qkv,a,w.z,z)){mm(q,w.qkv,x,a,n);mm(q,w.z,x,z,n);}
        if(!panels.branch(q,x,n,w.alpha,ga,w.beta,gb)){mm(q,w.alpha,x,ga,n);mm(q,w.beta,x,gb,n);}
        rates<<<n,HV,0,q>>>(ga,gb,w.a,w.bias);
        float* m=state+offset;
        require(!save||recall.size>=size_t(n-1)*RnnWords,"missing recurrent journal");
        if(save)gdn_run<true>(q,a,w.conv,ga,gb,m,pos,n,b,c,recall.p+offset,RnnWords);
        else gdn_run<false>(q,a,w.conv,ga,gb,m,pos,n,b,c,nullptr,0);
        gated_rms<<<n*HV,S,0,q>>>(c,z,w.gamma,a);mm(q,w.out,a,out,n);
    }
    void query(Stream q,const Attention& w,Memory& cache,int n,int pos,Scratch& tmp){
        if(!panels.branch(q,x,n,w.q,a,w.k,b,w.v,c)){
            mm(q,w.q,x,a,n);mm(q,w.k,x,b,n);mm(q,w.v,x,c,n);
        }
        // Contract scratch is dead here. Reuse it for tiled index projections.
        if(cache.limit>AttentionBudget){
            if(pos+n<=AttentionBudget||!panels.branch(q,x,n,w.ik,small,w.iq,norm)){
                mm(q,w.ik,x,small,n);
                if(pos+n>AttentionBudget)mm(q,w.iq,x,norm,n);
            }
        }
        bool striped=panels.enabled&&n>=2&&pos+n<=AttentionBudget&&!cache.remote_pages;
        for(int j=0;j<n;++j){
            int p=pos+j,seen=p+1;
            if(cache.limit>AttentionBudget){
                float* key=cache.tail.p+(p&7)*IndexWidth;
                duplicate(key,small+j*IndexWidth,IndexWidth*sizeof(float),q);
                if(!(seen&3))compress_index<<<1,IndexWidth,0,q>>>(cache.tail,w.ikn,cache.pool(p),p);
                if(seen>AttentionBudget){
                    rotate_index<<<4,IndexWidth,0,q>>>(norm+j*4*IndexWidth,w.iqn,tmp.a,p);
                    rank_pools<<<(seen/4+3)/4,128,0,q>>>(tmp.a,cache.directory,seen/4,tmp.pool_score);
                    filter_pools<<<1,256,0,q>>>(tmp.pool_score,seen/4,tmp.selected);
                }
            }
            if(striped)continue;
            auto qfull=a+j*2*HD*Q;auto qo=z+j*HD*Q;
            prepare_attention<<<Q+KV,HD,0,q>>>(qfull,b+j*KV*HD,c+j*KV*HD,w.qn,w.kn,qo,
                                                cache.row(p),p);
            evaluate_rows(q,cache,seen,qfull,qo,tmp,&window,j,n);
        }
        if(striped){
            dense_stripe(q,cache,pos,n,a,b,c,w.qn,w.kn,z,logits);
            ++striped_tiles;striped_rows+=n;
        }
        mm(q,w.out,z,out,n);
    }
    void expert(Stream q,const Experts& w,int layer,Ferry& cache,int n){
        if(!panels.branch(q,x,n,w.router,ga,w.ss,shared_gate)){
            mm(q,w.router,x,ga,n);mm(q,w.ss,x,shared_gate,n);
        }
        shortlist<<<n,E,0,q>>>(ga,routes,nullptr,0);
        cache.read_selection(q,routes,n);
        if(!panels.gate(q,x,n,w.sg,w.su,a)){
            mm(q,w.sg,x,a,n);mm(q,w.su,x,b,n);
            activate<<<n*F/256,256,0,q>>>(a,b);
        }
        mm(q,w.sd,a,shared_out,n);
        cache.route(q,w,layer,n,x,a,moe_out,shared_out,shared_gate,routes,out,Join{hc,inj,&panels});
        if(!panels.enabled)expand(q,n);
    }
};
} // namespace tide