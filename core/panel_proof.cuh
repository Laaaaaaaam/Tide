#pragma once
#include "wave.cuh"
using namespace tide;
// Compare a batched or singleton projection to the original separate kernels.
TIDE_EXPORT int panel_check(int kind,int cols,int ra,int rb,int rc,int mode,int pad,
                            Bytes packed,int bytes,const float* x,float* out,int values,U64* counts){
    try{
        require(kind==0||kind==8||kind==13||kind==30,"panel codec");
        require(cols>=256&&cols%256==0&&cols<=8192&&ra>=1&&ra<=8192&&rb>=1&&rb<=8192&&rc>=0&&rc<=512,"panel shape");
        require(mode>=0&&mode<=3&&pad>=0&&pad<=1024&&pad%4==0&&packed&&x&&out&&counts,"panel fixture");
        int auxiliary=mode==3?K:1;
        require(mode!=1||ra==R,"scaled epilogue");
        require(mode<2||(ra==F&&rb==ra&&!rc&&kind!=0),"gate layout");
        require(mode!=3||((kind==8||kind==13)&&!pad),"bank format");
        auto pitch=row_bytes(kind,cols)+size_t(pad);
        int per_row=mode<2?ra+rb+rc:ra;
        require(bytes>0&&size_t(bytes)==pitch*(ra+rb+rc)*auxiliary&&bytes<=(96<<20),"panel bytes");
        require(values==per_row*(mode==3?K:Width*(Width+1)/2),"output length");
        Queue q;Panels plan;
        Storage<Byte> weights(bytes);
        Storage<float> live(Width*cols),expected(values),actual(values),tmp(Width*F+K*F);
        Storage<Bytes> pointers(2*K);
        upload(weights,packed,bytes,q);upload(live,x,Width*cols*sizeof(float),q);
        TIDE_GPU(MemsetAsync(actual.p,255,values*sizeof(float),q));
        TIDE_GPU(MemsetAsync(expected.p,255,values*sizeof(float),q));
        auto make=[&](int offset,int rows){
            Mat m;
            if(rows){m.data=weights.p+offset*pitch;m.rows=rows;m.cols=cols;m.stride=pitch;m.type=kind;}
            return m;
        };
        auto a=make(0,ra),b=make(ra,rb),c=make(ra+rb,rc);
        auto bad=b;bad.type=kind==0?8:0;
        require(!plan.branch(q,live,1,a,actual,bad,tmp)&&!plan.gate(q,live,1,a,bad,tmp),"cross-codec grouping");
        plan.enabled=false;
        require(!plan.branch(q,live,1,a,actual,b,tmp)&&!plan.gate(q,live,1,a,b,tmp),"disabled grouping");
        plan.enabled=true;
        if(mode==3){
            std::array<Bytes,2*K> books{};
            for(int j=0;j<K;++j){
                int id=(j*5+1)%K;
                books[j]=weights.p+size_t(id)*2*ra*pitch;
                books[K+j]=books[j]+ra*pitch;
            }
            upload(pointers,books.data(),sizeof(books),q);
            auto indexed=[&](auto tag){
                constexpr int T=decltype(tag)::value;
                expert_mv<T>(q,pointers,K,cols,ra,live,expected,0);
                expert_mv<T>(q,pointers.p+K,K,cols,ra,live,tmp,0);
                activate<<<K*ra/256,256,0,q>>>(expected,tmp);
                require(plan.auxiliary<T>(q,pointers,K,cols,ra,live,actual),"indexed fallback");
            };
            if(kind==8)indexed(std::integral_constant<int,8>{});
            else indexed(std::integral_constant<int,13>{});
            q.wait();
        }else for(int n=1;n<=Width;++n){
            int offset=per_row*n*(n-1)/2;
            auto y=expected.p+offset,z=actual.p+offset;
            auto separate=[&](Mat w,float* dest){
                if(n==1)mv(q,w,live,dest);
                else mm(q,w,live,dest,n);
            };
            separate(a,y);
            if(mode==2){
                separate(b,tmp);
                activate<<<n*ra/256,256,0,q>>>(y,tmp);
                require(plan.gate(q,live,n,a,b,z),"gate fallback");
            }else{
                if(mode==1)scaled_swish<<<n,R,0,q>>>(y);
                separate(b,y+n*ra);
                if(rc)separate(c,y+n*(ra+rb));
                require(plan.branch(q,live,n,a,z,b,z+n*ra,c,rc?z+n*(ra+rb):nullptr,mode==1),"panel fallback");
            }
        }
        std::vector<float> gold(values);
        fetch(out,actual,values*sizeof(float),q);
        fetch(gold.data(),expected,values*sizeof(float),q);q.wait();
        require(!std::memcmp(gold.data(),out,values*sizeof(float)),"projection changed output");
        counts[0]=plan.calls;counts[1]=plan.combined;counts[2]=plan.saved;
        return 0;
    }catch(const std::exception& e){fprintf(stderr,"%s\n",e.what());return 1;}
}
TIDE_EXPORT int stripe_check(int base,int live,const __half* history,const float* raw,const float* keys,
                             const float* vals,const float* qn,const float* kn,float* out){
    try{
        int end=base+live;
        require(base>=0&&live>=2&&live<=Width&&end<=AttentionBudget&&history&&raw&&keys&&vals&&qn&&kn&&out,"stripe fixture");
        Queue q;Scratch tmp(AttentionBudget);Memory mem;mem.reserve(AttentionBudget);
        for(int start=0;start<end;start+=PageCells){
            mem.add(q,false);
            size_t bytes=size_t(std::min(PageCells,end-start))*RowWidth*sizeof(__half);
            upload(mem.row(start),history+size_t(start)*RowWidth,bytes,q);
        }
        Storage<float> qr(live*2*Q*HD),kr(live*KV*HD),vr(live*KV*HD),norm(2*HD);
        Storage<float> result(live*Q*HD),reference(live*Q*HD),slab(live*Q*AttentionBudget);
        upload(qr,raw,qr.size*sizeof(float),q); upload(kr,keys,kr.size*sizeof(float),q);
        upload(vr,vals,vr.size*sizeof(float),q);upload(norm,qn,HD*sizeof(float),q);upload(norm.p+HD,kn,HD*sizeof(float),q);
        // Fill dead rows with invalid values. No causal head can observe them.
        TIDE_GPU(MemsetAsync(slab.p,255,slab.size*sizeof(float),q));
        dense_stripe(q,mem,base,live,qr,kr,vr,norm,norm.p+HD,result,slab);
        std::vector<__half> lines(live*RowWidth),gold_lines(live*RowWidth);
        for(int j=0;j<live;++j)
            fetch(lines.data()+j*RowWidth,mem.row(base+j),RowWidth*sizeof(__half),q);
        for(int j=0;j<live;++j){
            float* input=qr.p+j*2*Q*HD;
            float* prior=reference.p+j*Q*HD;
            prepare_attention<<<Q+KV,HD,0,q>>>(input,kr.p+j*KV*HD,vr.p+j*KV*HD,norm,norm.p+HD,prior,
                                                 mem.row(base+j),base+j);
            evaluate_rows(q,mem,base+j+1,input,prior,tmp);
            fetch(gold_lines.data()+j*RowWidth,mem.row(base+j),RowWidth*sizeof(__half),q);
        }
        std::vector<float> gold(result.size);
        fetch(out,result,result.size*sizeof(float),q);fetch(gold.data(),reference,result.size*sizeof(float),q);q.wait();
        require(!std::memcmp(lines.data(),gold_lines.data(),lines.size()*sizeof(__half)),"wrong stripe KV");
        require(!std::memcmp(out,gold.data(),result.size*sizeof(float)),"causal stripe drift");
        return 0;
    }catch(const std::exception& e){fprintf(stderr,"%s\n",e.what());return 1;}
}