#include "attention.cuh"
#include "experts.cuh"
#include "scan.cuh"
#include <cstdio>
#include "panel_proof.cuh"
#include "residual_proof.cuh"
#include "shelf_proof.cuh"
#include "ahead_proof.cuh"
using namespace tide;
__global__ void prior_filter(const float* scores,int count,int* out){ordered_pools(scores,count,out,false);}
TIDE_EXPORT int rank_test(int count,const float* x,int* groups,int* chosen,float* factors){
    try{
        require(count>=512&&count<=65536,"index lengths");
        Queue q;Storage<float> scores(count);Storage<int> ids(1024);Storage<Route> answer(1);
        upload(scores,x,count*sizeof(float),q);
        filter_pools<<<1,256,0,q>>>(scores,count,ids);
        prior_filter<<<1,256,0,q>>>(scores,count,ids.p+512);
        shortlist<<<1,256,0,q>>>(scores,answer,nullptr,0);
        Route top{};
        fetch(&top,answer,sizeof(top),q);fetch(groups,ids,512*sizeof(int),q);q.wait();
        std::array<int,512> prior{};
        fetch(prior.data(),ids.p+512,512*sizeof(int),q);q.wait();
        require(std::equal(prior.begin(),prior.end(),groups),"radix order mismatch");
        std::copy_n(top.id,K,chosen);std::copy_n(top.coeff,K,factors);return 0;
    }catch(const std::exception& e){fprintf(stderr,"%s\n",e.what());return 1;}
}
TIDE_EXPORT int observe(int type,int cols,int rows,Bytes data,const float* x,float* decoded_out,float* y){
    try{
        require(cols>=32&&cols%32==0&&cols<=8192&&rows>0&&rows<=64,"math fixture dimensions");
        Queue s;
        size_t bytes=row_bytes(type,cols)*rows;
        Storage<Byte> packed(bytes);Storage<float> a(cols),d(cols*rows),o(rows);
        upload(packed,data,bytes,s);upload(a,x,cols*sizeof(float),s);
        gather(s,packed,type,cols*rows,d);
        Mat m;m.data=packed;m.type=type;m.cols=cols;m.rows=rows;m.stride=bytes/rows;
        mv(s,m,a,o);
        fetch(decoded_out,d,cols*rows*sizeof(float),s);fetch(y,o,rows*sizeof(float),s);s.wait();
        return 0;
    }catch(const std::exception& e){fprintf(stderr,"%s\n",e.what());return 1;}
}
TIDE_EXPORT int context_check(int n,int mode,const float* qn,const float* qraw,const __half* kv,
                              const float* index_scores,float* out){
    try{
        require(n>=1&&n<=16384,"attention fixture length");Queue q;Scratch t(n,mode!=0);
        Memory pages;pages.reserve(n);
        upload(t.a,qraw,H*sizeof(float),q);
        require(mode>=0&&mode<=4,"page placement");
        require(t.compact.size==(mode?MaxAttended*RowWidth:0),"mapped reserve changed");
        for(int base=0;base<n;base+=PageCells){
            bool remote=mode==4||mode==1||(mode==2&&((base/PageCells)&1))||(mode==3&&base>0);
            pages.add(q,remote);
            if(mode==3&&base>0){
                int old=pages.coldest();
                pages.stage_retirement(q,old);q.wait();pages.claim_recent(old);pages.publish(q);q.wait();
                require(old==base/PageCells-1&&pages.remote_pages==base/PageCells&&pages.owned.back()->local.p,"KV tier accounting");
            }
            size_t span=size_t(std::min(n-base,PageCells))*RowWidth*sizeof(__half);
            const __half* data=kv+size_t(base)*RowWidth;
            if(pages.owned.back()->mapped.p)std::memcpy(pages.owned.back()->mapped.p,data,span);
            else upload(pages.row(base),data,span,q);
        }
        RowWindow window;
        int start=mode==4?std::max(1,n-3):n;
        if(mode==4)window.reserve(q,n);
        std::array<std::vector<float>,3> probes;
        for(int seen=start;seen<=n;++seen){
            if(seen>AttentionBudget){
                const float* selected_scores=index_scores;
                if(seen<n){
                    // Distinct sparse order per query: not just a shared prefix.
                    auto& probe=probes[seen-start];
                    probe.resize(seen/4);
                    for(int i=0;i<seen/4;++i)
                        probe[i]=float((i*109+seen*17)%(29+seen%13));
                    selected_scores=probe.data();
                }
                upload(t.pool_score,selected_scores,(seen/4)*sizeof(float),q);
                filter_pools<<<1,256,0,q>>>(t.pool_score,seen/4,t.selected);
            }
            upload(t.z,qn,HD*Q*sizeof(float),q);
            evaluate_rows(q,pages,seen,t.a,t.z,t,&window,seen-start,n-start+1);
        }
        fetch(out,t.z,Q*HD*sizeof(float),q);
        if(n>=256){
            // Recompute with one independent query head per warp.
            upload(t.z,qn,HD*Q*sizeof(float),q);
            int count=n<=AttentionBudget?n:AttentionBudget+(n&3);
            score_context<<<dim3((count+3)/4,Q),128,0,q>>>(t.z,pages.directory,nullptr,n,count,t.selected,t.dots);
            weighted_context<<<Q,HD,0,q>>>(t.dots,pages.directory,nullptr,n,count,t.selected,t.a,t.z);
            std::array<float,Q*HD> prior{};
            fetch(prior.data(),t.z,Q*HD*sizeof(float),q);q.wait();
            require(std::memcmp(out,prior.data(),sizeof(float)*Q*HD)==0,"grouped query drift");
        }else q.wait();
        return 0;
    }catch(const std::exception& ex){fprintf(stderr,"%s\n",ex.what());return 1;}
}

TIDE_EXPORT int index_check(int groups,const float* pools,const float* queries,float* result,int* chosen){
    try{
        require(groups>=512&&groups<=65536,"index count");Queue q;
        int count=(groups+PoolCells-1)/PoolCells;
        Storage<Address> dir(count);std::vector<Address> map(count);
        Storage<float> arena(size_t(count)*PoolCells*IndexWidth);
        Storage<float> a(4*IndexWidth),scores(groups);Storage<int> selection(512);
        // Reverse physical page order to catch accidental contiguous reads.
        for(int i=0;i<count;++i){
            int n=std::min(groups-i*PoolCells,PoolCells);
            map[i].pool=arena.p+(count-1-i)*PoolCells*IndexWidth;
            upload(map[i].pool,pools+i*PoolCells*IndexWidth,n*IndexWidth*sizeof(float),q);
        }
        upload(dir,map.data(),map.size()*sizeof(Address),q);
        upload(a,queries,4*IndexWidth*sizeof(float),q);
        rank_pools<<<(groups+3)/4,128,0,q>>>(a,dir,groups,scores);
        filter_pools<<<1,256,0,q>>>(scores,groups,selection);
        fetch(chosen,selection,512*sizeof(int),q);
        fetch(result,scores,groups*sizeof(float),q);q.wait();return 0;
    }catch(const std::exception& ex){fprintf(stderr,"%s\n",ex.what());return 1;}
}
TIDE_EXPORT int band_check(int rows,int split,int mode,Bytes packed,const float* inputs,
                           const float* shared_data,const float* gates,float* result,float* oracle){
    try{
        require(rows>=1&&rows<=Width&&split>=0&&split<=16&&mode>=0&&mode<=2,"band test dimensions");
        constexpr int available=16;
        Queue q;Queue io;
        Storage<Byte> source(size_t(available)*ExpertBytes);
        Storage<float> live(rows*D),common(rows*D),gate(rows);
        Storage<Route> routes(rows);
        Storage<Band> plan(Slots);
        Storage<Bytes> banks(rows*K*3);
        Storage<float> a(rows*K*F),b(rows*K*F),before(rows*K*D),after(rows*K*D);
        Storage<float> answer(rows*D),direct(rows*D);
        std::array<Route,Width> records{};std::array<int,Slots> keys{};
        std::array<Bytes,Slots*3> pointers{};
        std::array<Band,Slots> host{};
        upload(source,packed,source.size,q);
        upload(live,inputs,rows*D*sizeof(float),q);
        upload(common,shared_data,rows*D*sizeof(float),q);upload(gate,gates,rows*sizeof(float),q);
        for(int r=0;r<rows;++r)for(int j=0;j<K;++j){
            int key=mode==0?(j+3*r)%K:mode==1?(j+r*5)%available:(j+K*(r&1))%available;
            keys[r*K+j]=records[r].id[j]=key;records[r].coeff[j]=float(j+1)/36.f;
            auto src=source.p+size_t(key)*ExpertBytes;
            int off=3*r*K+j;pointers[off]=src;
            pointers[off+K]=src+GUStride;pointers[off+2*K]=src+2*GUStride;
        }
        upload(routes,records.data(),rows*sizeof(Route),q);
        upload(banks,pointers.data(),rows*3*K*sizeof(Bytes),q);
        for(int r=0;r<rows;++r){
            auto ptr=banks.p+3*r*K;
            expert_mv<23>(q,ptr,K,D,F,live.p+r*D,a,0);
            expert_mv<23>(q,ptr+K,K,D,F,live.p+r*D,b,0);
            activate<<<K*F/256,256,0,q>>>(a,b);
            expert_mv<12>(q,ptr+2*K,K,F,D,a,before.p+r*K*D,F);
        }
        merge_experts<<<dim3(D/256,rows),256,0,q>>>(before,common,gate,routes,direct);
        auto group=plan_groups(host.data(),keys.data(),rows,[&](int,int id){
            return Destination{source.p+size_t(id)*ExpertBytes,id<split};
        });
        upload(plan,host.data(),group.total*sizeof(Band),q);
        // Force two independent streams to execute disjoint bands concurrently.
        // All inputs are resident in this synthetic test; DMA is checked separately.
        Fence ready,finished;
        ready.mark(q);ready.into(io);
        run_bands(io,plan.p+group.ready,group.total-group.ready,live,a,after);
        run_bands(q,plan,group.ready,live,a,after);
        finished.mark(io);finished.into(q);
        merge_experts<<<dim3(D/256,rows),256,0,q>>>(after,common,gate,routes,answer);
        fetch(result,answer,rows*D*sizeof(float),q);fetch(oracle,direct,rows*D*sizeof(float),q);
        q.wait();io.wait();return 0;
    }catch(const std::exception& e){fprintf(stderr,"%s\n",e.what());return 1;}
}

__global__ void mismatch(const float* a,const float* b,int n,int* count){
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j<n&&__float_as_uint(a[j])!=__float_as_uint(b[j]))atomicAdd(count,1);
}
TIDE_EXPORT int scan_check(int n,int pos,int save,const float* x,const float* w,const float* alpha,
                           const float* beta,const float* initial){
    try{
        require(n>=1&&n<=Width&&pos>=0&&pos<=262144-n&&(save==0||(save==1&&n<=VerifyWidth)),"scan test arguments");
        constexpr int stride=GDNWords+32;
        Queue q;
        Storage<float> raw(n*Channels),conv(4*Channels),decay(n*HV),gate(n*HV);
        Storage<float> active(GDNWords),expected(GDNWords),actual_tape(stride*(VerifyWidth-1)),reference_tape(stride*(VerifyWidth-1));
        Storage<float> packed(n*Channels),packed_ref(n*Channels),y(n*HV*S),y_ref(n*HV*S);
        Storage<int> bad(1);bad.zero(q);actual_tape.zero(q);reference_tape.zero(q);
        upload(raw,x,raw.size*sizeof(float),q);upload(conv,w,conv.size*sizeof(float),q);
        upload(decay,alpha,decay.size*sizeof(float),q);upload(gate,beta,gate.size*sizeof(float),q);
        upload(active,initial,active.size*sizeof(float),q);duplicate(expected,active,active.size*sizeof(float),q);
        for(int j=0;j<n;++j){
            delta_conv<<<Channels/S,S,0,q>>>(raw.p+j*Channels,conv,expected.p+StateWords,pos+j,packed_ref.p+j*Channels);
            evolve<<<HV*S/4,128,0,q>>>(packed_ref.p+j*Channels,decay.p+j*HV,gate.p+j*HV,expected,y_ref.p+j*HV*S);
            if(save&&j+1<n)duplicate(reference_tape.p+j*stride,expected,GDNWords*sizeof(float),q);
        }
        if(save)gdn_run<true>(q,raw,conv,decay,gate,active,pos,n,packed,y,actual_tape,stride);
        else gdn_run<false>(q,raw,conv,decay,gate,active,pos,n,packed,y,nullptr,0);
        auto compare=[&](Storage<float>& a,Storage<float>& b){
            require(a.size==b.size,"scan buffer shape");
            mismatch<<<(a.size+255)/256,256,0,q>>>(a,b,int(a.size),bad);
        };
        compare(packed,packed_ref);compare(y,y_ref);compare(active,expected);compare(actual_tape,reference_tape);
        int result=-1;fetch(&result,bad,sizeof(result),q);q.wait();return result;
    }catch(const std::exception& e){fprintf(stderr,"%s\n",e.what());return -1;}
}
// All expert weights below originate in caller-provided synthetic memory.
// A phase changes only transport order, never its logical weight IDs.
TIDE_EXPORT int shipping_check(int scenario,int count,const int* widths,Bytes raw,const float* x,
                                const float* shared_data,const float* gates,float* output,U64* observations){
    try{
        require(scenario>=0&&scenario<6&&count>=2&&count<=16,"shipping fixture dimensions");
        constexpr int rows=Width;
        const int cache_mb=scenario==1?13:scenario==3?26:0;
        const int host_mb=scenario==2||scenario==3?104:0;
        const int lanes=scenario==4?1:2;
        Queue q;
        auto ferry=std::make_unique<Ferry>(cache_mb,host_mb,lanes,false);
        require(ferry->borrow()&&ferry->wide,"missing optional staging space");
        Storage<float> in(rows*D),common(rows*D),coeff(rows),act(rows*K*F),bank(rows*K*D),result(rows*D);
        Storage<Route> route(rows);
        upload(in,x,in.size*sizeof(float),q);upload(common,shared_data,common.size*sizeof(float),q);
        upload(coeff,gates,coeff.size*sizeof(float),q);
        Experts ex{};ex.gate=raw;ex.up=raw+Slots*GUStride;ex.down=raw+2*Slots*GUStride;
        std::array<Route,rows> ranks{};
        for(int j=0;j<rows*K;++j){
            int r=j/K,k=j%K;
            int expert=scenario==5?((r*3+k)%16):((j*19)%Slots);
            ranks[r].id[k]=expert;ranks[r].coeff[k]=float(k+1)/36.f;
        }
        upload(route,ranks.data(),sizeof(ranks),q);q.wait();
        for(int i=0;i<count;++i){
            int width=widths[i];
            require(width==0||width==2||width==4||width==8,"test transport grain");
            ferry->grain=width;
            U64 before=ferry->tally.transferred,hot=ferry->supply.hits,groups=ferry->shipping_groups;
            U64 previous=ferry->shipping_batches,early=ferry->supply.early_jobs;
            ferry->open_frame(rows,false);ferry->read_selection(q,route,rows);
            auto start=TimePoint::now();
            ferry->route(q,ex,0,rows,in,act,bank,common,coeff,route,result);
            q.wait();U64 elapsed=nanos(start);ferry->settle(rows);
            float* dest=output+size_t(i)*rows*D;
            fetch(dest,result,result.size*sizeof(float),q);q.wait();
            if(i)require(!std::memcmp(output,dest,result.size*sizeof(float)),"shipment changed expert output");
            U64* record=observations+6*i;
            record[0]=elapsed;record[1]=ferry->tally.transferred-before;record[2]=ferry->supply.hits-hot;
            record[3]=ferry->shipping_groups-groups;record[4]=ferry->shipping_batches-previous;
            record[5]=ferry->supply.early_jobs-early;
        }
        ferry->release();require(!ferry->wide,"held optional storage");
        return 0;
    }catch(const std::exception& e){fprintf(stderr,"%s\n",e.what());return 1;}
}
