#pragma once
#include "courier.cuh"
#include "bands.cuh"
#include "resident.hpp"
namespace tide {
DEV bool stronger(float x,int i,float y,int j){return x>y||(x==y&&i<j);}
DEV void reduce_winner(float& x,int& id){
    #pragma unroll
    for(int shift=16;shift;shift>>=1){
        float alt=TIDE_DOWN(x,shift);int other=TIDE_DOWN(id,shift);
        if(stronger(alt,other,x,id)){x=alt;id=other;}
    }
}
__global__ void shortlist(const float* logits,Route* route,const Site* directory,int active){
    // Each of eight logical warps contributes its best remaining candidate.
    __shared__ float scores[8];__shared__ int ids[8],taken;
    logits+=blockIdx.x*E;route+=blockIdx.x;
    int me=threadIdx.x;float x=logits[me];
    for(int j=0;j<K;++j){
        float best=x;int id=me;
        reduce_winner(best,id);
        if(!(me&31)){scores[me/32]=best;ids[me/32]=id;}
        __syncthreads();
        if(me<32){
            best=me<8?scores[me]:-__int_as_float(0x7f800000);id=me<8?ids[me]:E;
            reduce_winner(best,id);
            if(!me){taken=id;route->id[j]=id;route->coeff[j]=best;}
        }
        __syncthreads();
        if(me==taken)x=-__int_as_float(0x7f800000);
        __syncthreads();
    }
    if(!me){
        float peak=route->coeff[0],z=0;
        for(int j=0;j<K;++j){float e=expf(route->coeff[j]-peak);route->coeff[j]=e;z+=e;}
        for(int j=0;j<K;++j)route->coeff[j]/=z;
        if(directory){
            #pragma unroll
            for(int j=0;j<K;++j){
                int id=route->id[j];
                route->id[j]=unsigned(id)<E?wire_id(id,directory[id],active):-1;
            }
        }
    }
}
__global__ void activate(float* gate,const float* up){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    gate[i]=swish(gate[i])*up[i];
}
__global__ void merge_experts(const float* values,const float* shared,const float* shared_gate,
                              const Route* choice,float* result){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    int token=blockIdx.y;
    values+=token*D*K;shared+=token*D;result+=token*D;choice+=token;
    float total=shared[i]*sig(shared_gate[token]);
    #pragma unroll
    for(int j=0;j<K;++j)total=fmaf(choice->coeff[j],values[D*j+i],total);
    result[i]=total;
}
// After weighted reduction the expert output has no other consumer in
// normal inference. Preserve a separate output only for trace/oracle users.
__global__ void merge_residual(const float* values,const float* common,const float* shared_gate,
                               const Route* route,float* hc,const float* gains){
    int j=blockIdx.x*blockDim.x+threadIdx.x,row=blockIdx.y;
    values+=row*D*K;common+=row*D;hc+=row*H;gains+=row*4;route+=row;
    float total=common[j]*sig(shared_gate[row]);
    #pragma unroll
    for(int i=0;i<K;++i)total=fmaf(route->coeff[i],values[D*i+j],total);
    #pragma unroll
    for(int i=0;i<4;++i)hc[D*i+j]=fmaf(2.f*sig(gains[i]*.25f),total,hc[D*i+j]);
}
struct Join {
    float* hc=nullptr;
    const float* gains=nullptr;
    Panels* plan=nullptr;
    bool apply(Stream q,int rows,const float* routed,const float* common,const float* gate,const Route* route)const{
        if(!plan||!plan->enabled)return false;
        require(hc&&gains&&rows>=1&&rows<=Width,"missing expert residual");
        merge_residual<<<dim3(D/256,rows),256,0,q>>>(routed,common,gate,route,hc,gains);
        ++plan->expert_joins;
        return true;
    }
};
__global__ void choose_mtp(const Route* route,Bytes gu,Bytes down,Bytes* banks) {
    constexpr int panel=F*D/32*34;
    int j=threadIdx.x,expert=route->id[j];
    banks[j]=gu+expert*panel*2;
    banks[j+K]=banks[j]+panel;
    banks[j+2*K]=down+expert*panel;
}
__global__ void choose_bundled(const Route* route,Bytes gate,Bytes up,Bytes down,Bytes* banks){
    constexpr int panel=D*F/256*176;
    int j=threadIdx.x;int base=route->id[j]*panel;
    banks[j]=gate+base;banks[j+K]=up+base;banks[j+2*K]=down+base;
}
// Spindrift: bounded two-bank transfer plus per-key, lazily aging admission.
// Staging slots do not count as hits. No in-flight expert can be evicted by a
// second selection in the same row, even with the smallest legal cache.
// 128-expert slabs can be released without rebasing surviving pointers. The
// extra scratch bank owns all one-shot/bypassed weights and never shrinks.
struct DeviceDeck {
    static constexpr int Group=128;
    // The ordinary four-row path never pays for wide one-shot slots.
    static constexpr int Base=K*VerifyWidth;
    Storage<Byte> bypass{size_t(Base)*ExpertBytes};
    std::vector<Storage<Byte>> slabs;
    int active=0;
    void reserve(int count){
        active=count;slabs.reserve((count+Group-1)/Group);
        for(int base=0;base<count;base+=Group)slabs.emplace_back(size_t(std::min(count-base,Group))*ExpertBytes);
    }
    Byte* at(int slot)const{
        require(slot>=0&&slot<active+Base,"ordinary slot bounds");
        if(slot>=active)return bypass.p+size_t(slot-active)*ExpertBytes;
        return slabs[slot/Group].p+size_t(slot%Group)*ExpertBytes;
    }
    int shrink(int mb){
        U64 desired=U64(mb)<<20,freed=0;
        while(!slabs.empty()&&freed<desired){
            freed+=slabs.back().size;slabs.pop_back();
        }
        active-=int(freed/ExpertBytes);
        return int(freed>>20);
    }
};
// The address vector is immutable for the lifetime of the directory.
// DeviceDeck never reallocates retained slabs. It can only remove a suffix;
// visible_site masks discarded entries before reading any dead pointer.
// No host-mapped table, spin kernel, new stream, or extra per-layer upload.
struct HotDirectory {
    Storage<Site> label{Population};
    Storage<Bytes> address;
    AheadGate gate{};
    HotDirectory(Stream q,const DeviceDeck& bank,const Ledger& items):address(bank.active){
        std::vector<Bytes> pointers(bank.active);
        std::array<Site,Population> view{};
        std::array<int,LayerCount> live{};
        for(int slot=0;slot<bank.active;++slot)pointers[slot]=bank.at(slot);
        for(int key=0;key<Population;++key){
            int slot=items[key].slot;
            require(slot>=-1&&slot<bank.active,"corrupt initial expert directory");
            view[key]=static_cast<Site>(slot+1);
            if(slot>=0)++live[key/E];
        }
        for(int i=0;i<LayerCount;++i)if(live[i]>=K)gate.history[i]=2;
        try{
            upload(address,pointers.data(),address.size*sizeof(Bytes),q);
            upload(label,view.data(),label.size*sizeof(Site),q);
            TIDE_GPU(StreamSynchronize(q));
        }catch(...){(void)TIDE_RT(StreamSynchronize)(q);throw;}
    }
    U64 memory()const{return address.size*sizeof(Bytes)+label.size*sizeof(Site);}
};
struct Ferry : Choice {
    Courier supply;
    struct Landing {
        Host<Byte> data{size_t(DeviceDeck::Base)*ExpertBytes};
        Host<Band> table{Slots};
        Fence copied;
        bool used=false;
    };
    // The route-selection fence implies all earlier weight consumers have
    // finished. Thus a single extra staging span can serve both landing banks.
    static constexpr size_t Extension=size_t(Slots-DeviceDeck::Base)*ExpertBytes;
    struct Extra {
        Storage<Byte> device{Extension};
        Host<Byte> host{Extension};
    };
    std::unique_ptr<Extra> wide;
    U64 epoch=0;
    DeviceDeck cache;
    std::unique_ptr<HotDirectory> directory;
    AheadCounts ahead_stats{};
    bool enable_ahead(Stream q,bool enable){
        require(!width,"mid-frame change of resident routing");
        TIDE_GPU(StreamSynchronize(q));
        if(!enable||!capacity)directory.reset();
        else if(!directory){
            directory=std::make_unique<HotDirectory>(q,cache,items);
            ahead_stats.setup+=directory->memory();
        }
        return bool(directory);
    }
    const Site* earlier(int layer)const{
        return directory&&directory->gate.issue(layer,1,capacity,dual)?
               directory->label.p+layer*E:nullptr;
    }
    Landing stages[2];
    Host<Route> picks{Width};
    Fence available,received;
    std::array<Fence,Manifest::MaxFlights> boundaries;
    int grain=0;
    U64 shipping_plans=0,shipping_groups=0,shipping_batches=0;
    Storage<Band> dispatch{Slots};
    Queue io;
    bool dual=true;
    U64 trimmed_mb=0;
    explicit Ferry(int mb,int host,int lanes,bool hints):supply(host,lanes,hints){
        require(mb>=0&&mb<=16384,"resident cache size");
        capacity=std::min(int((U64(mb)<<20)/ExpertBytes),LayerCount*E);
        cache.reserve(capacity);initialize(capacity,Policy::Legacy);
    }
    ~Ferry(){if(io.q)(void)TIDE_RT(StreamSynchronize)(io.q);}
    bool borrow(){
        if(wide)return true;
        require(!width,"wide reservation during a tile");
        auto room=WorkingSet::room();
        size_t available=0,total=0;
        TIDE_GPU(MemGetInfo(&available,&total));
        if(available<(2048u<<20)+Extension)return false;
#ifdef _WIN32
        if(room.ram<8192+(Extension>>20)||room.commit<7168+(Extension>>20))return false;
#endif
        try {wide=std::make_unique<Extra>();}
        catch(const DeviceExhausted&){
            // Only an out-of-memory condition permits retry at four rows.
            // The failed RAII construction already returned either half.
            auto previous=TIDE_RT(GetLastError)();
            try{checked(previous,__LINE__);}catch(const DeviceExhausted&){}
            return false;
        }catch(const std::bad_alloc&){return false;}
        return true;
    }
    void release(){
        // Entry is always after the compute-stream barrier and settlement.
        require(!width,"wide return during a tile");
        wide.reset();
    }
    int trim(int mb){
        int released=cache.shrink(mb);
        trim_to(cache.active);trimmed_mb+=released;
        return released;
    }
    void read_selection(Stream q,Route* selected,int rows){
        fetch(picks,selected,sizeof(Route)*rows,q);available.mark(q);
    }
    void read_selection(Stream q,Scratch& t){read_selection(q,t.route,1);}
    void recover(){
        // Only after a failed mutation. No stale descriptor may point at a
        // slot for which the weight DMA never completed.
        io.wait();invalidate();supply.clear();
        if(directory){
            directory->gate=AheadGate{};
            directory->label.zero(io);
            io.wait();
        }
        for(auto& stage:stages)stage.used=false;
    }
    void route(Stream q,const Experts& ex,int layer,int rows,const float* x,float* act,float* output,
               const float* common,const float* gate,const Route* routes,float* result,Join joining={},bool ahead=false){
        Site* book=directory?directory->label.p:nullptr;
        if(ahead){
            require(rows==1&&earlier(layer),"untagged or batched resident issue");
            // Both resident kernels are submitted before waiting for routing
            // on the host. The shared MLP has finished using act on stream q.
            issue_resident(q,routes,directory->address.p,capacity,x,act,output);
        }
        // The route fence is also our proof that every earlier consumer of
        // candidate victim slots (on either stream) is finished.
        available.wait();
        Landing& stage=stages[(epoch++)&1];
        if(stage.used)stage.copied.wait();
        if(!(epoch%640))supply.pressure(items);
        int n=rows*K;
        supply.begin(items,n,capacity);
        require(rows<=VerifyWidth||wide,"unreserved wide expert bank");
        std::array<int,Slots> key{};
        for(int j=0;j<n;++j){
            Route& r=picks.p[j/K];int id=r.id[j%K];
            if(ahead)r.id[j%K]=id=canonical_expert(id,layer,items);
            if(unsigned(id)>=E||!std::isfinite(r.coeff[j%K]))throw std::runtime_error("non-finite routing");
            key[j]=layer*E+id;
        }
        visit(layer,key.data(),rows);
        std::array<Parcel,Slots> jobs{},cached{};
        int fresh=0,hot=0,granted=0;
        Band* plan=stage.table.p;
        auto resolve=[&](int j,int id)->Destination{
            bool present=items[key[j]].slot>=0;
            int victim=-1;
            int slot=allocate(key[j],j,&victim);
            Change edit=book?admission(key[j],victim,slot,capacity,present):Change{};
            if(edit.key>=0)++granted;
            int spill=slot-cache.active-DeviceDeck::Base;
            if(spill>=0)require(wide&&spill<Slots-DeviceDeck::Base,"wide slot bounds");
            Byte* ptr=spill>=0?wide->device.p+size_t(spill)*ExpertBytes:cache.at(slot);
            if(!present){
                Demand& choice=items[key[j]];
                bool reused=choice.host>=0;
                Byte* tmp=j>=DeviceDeck::Base?wide->host.p+size_t(j-DeviceDeck::Base)*ExpertBytes:
                                                stage.data.p+size_t(j)*ExpertBytes;
                Byte* src=supply.landing(items,key[j],clock,fill==capacity,tmp,policy);
                if(reused)cached[hot++]={id,src,ptr,false};
                else {
                    jobs[fresh++]={id,src,ptr,!choice.touched};choice.touched=true;
                }
                tally.transferred+=ExpertBytes;
            }
            return {ptr,present,edit};
        };
        auto groups=plan_groups(plan,key.data(),rows,resolve);
        int count=groups.total,ready=groups.ready,late=count-ready;
        require(fresh+hot==late,"band accounting");
        ahead_stats.record(rows,count,ready,granted,ahead,bool(directory));
        if(directory)directory->gate.see(layer,ready,granted,count);
        tally.requests+=n;tally.repeated+=n-count;
        tally.bands+=count;
        bool overlap=dual&&ready&&late;
        if(overlap){++tally.split;tally.early+=ready;}
        if(dual&&Manifest::enabled(late,grain)){
            // Emit one immutable subspan at a time. Neither the pinned table
            // nor the device table is rewritten while its consumer is live.
            Manifest batch;
            batch.set(plan+ready,key.data(),late,grain);
            if(ready&&!ahead){
                upload(dispatch,plan,sizeof(Band)*ready,q);
                run_bands(q,dispatch,ready,x,act,output);
            }
            auto submit=[&](const Parcel& p){
                p.send(io);
                auto part=batch.arrive(p.id,p.device,plan+ready);
                if(!part.count)return;
                int start=ready+part.start;
                upload(dispatch.p+start,plan+start,sizeof(Band)*part.count,io);
                Fence& mark=boundaries[batch.flights-1];
                mark.mark(io);mark.into(q);
                run_bands(q,dispatch.p+start,part.count,x,act,output,book);
            };
            try{
                for(int i=0;i<hot;++i)submit(cached[i]);
                supply.deliver(ex,jobs.data(),fresh,true,submit);
                require(batch.complete(),"incomplete shipping plan");
            }catch(...){
                (void)TIDE_RT(StreamSynchronize)(io.q);throw;
            }
            ++shipping_plans;shipping_groups+=late;shipping_batches+=batch.flights;
        }else{
            Stream copy=overlap?io.q:q;
            if(!ahead)upload(dispatch,plan,sizeof(Band)*count,q);
            else if(late)upload(dispatch.p+ready,plan+ready,sizeof(Band)*late,copy);
            if(overlap&&!ahead)run_bands(q,dispatch,ready,x,act,output);
            try{
                for(int i=0;i<hot;++i)cached[i].send(copy);
                supply.deliver(ex,jobs.data(),fresh,dual&&grain!=0,[&](const Parcel& item){item.send(copy);});
                if(overlap){received.mark(copy);received.into(q);}
            }catch(...){
                if(overlap)(void)TIDE_RT(StreamSynchronize)(copy);
                throw;
            }
            if(overlap||ahead)run_bands(q,dispatch.p+ready,late,x,act,output,book);
            else run_bands(q,dispatch,count,x,act,output,book);
        }
        stage.copied.mark(q);stage.used=true;
        // Scalar decode and tiled verification both leave through this reduction.
        if(!joining.apply(q,rows,output,common,gate,routes))
            merge_experts<<<dim3(D/256,rows),256,0,q>>>(output,common,gate,routes,result);
    }
};
inline void choose(Stream s,const Experts& e,Scratch& t,const Site* book=nullptr,int active=0){
    if(!t.panels.branch(s,t.in,1,e.router,t.ax,e.ss,t.bx)){
        mv(s,e.router,t.in,t.ax);mv(s,e.ss,t.in,t.bx);
    }
    shortlist<<<1,E,0,s>>>(t.ax,t.route,book,active);
}
inline void shared(Stream s,const Experts& e,Scratch& t){
    if(!t.panels.gate(s,t.in,1,e.sg,e.su,t.a)){
        mv(s,e.sg,t.in,t.a);mv(s,e.su,t.in,t.b);
        activate<<<F/256,256,0,s>>>(t.a,t.b);
    }
    mv(s,e.sd,t.a,t.shared);
}
template<int Gu,int Down> inline void run_banks(Stream s,Scratch& t){
    if(!t.panels.auxiliary<Gu>(s,t.banks,K,D,F,t.in,t.a)){
        expert_mv<Gu>(s,t.banks,K,D,F,t.in,t.a,0);
        expert_mv<Gu>(s,t.banks+K,K,D,F,t.in,t.b,0);
        activate<<<K*F/256,256,0,s>>>(t.a,t.b);
    }
    expert_mv<Down>(s,t.banks+2*K,K,F,D,t.a,t.routed,F);
    merge_experts<<<D/256,256,0,s>>>(t.routed,t.shared,t.bx,t.route,t.out);
}
inline void trunk_moe(Stream s,const Experts& e,Ferry& c,int layer,Scratch& t,float* residual,bool trace=false){
    const Site* early=trace?nullptr:c.earlier(layer);
    choose(s,e,t,early,c.capacity);c.read_selection(s,t);
    shared(s,e,t);
    c.route(s,e,layer,1,t.in,t.a,t.routed,t.shared,t.bx,t.route,t.out,
            residual?Join{residual,t.inj,&t.panels}:Join{},early!=nullptr);
}
inline void auxiliary_moe(Stream s,const Experts& e,Scratch& t){
    choose(s,e,t);
    if(e.up){
        choose_bundled<<<1,K,0,s>>>(t.route,e.gate,e.up,e.down,t.banks);
        shared(s,e,t);run_banks<13,13>(s,t);
        return;
    }
    choose_mtp<<<1,K,0,s>>>(t.route,e.gate,e.down,t.banks);
    shared(s,e,t);run_banks<8,8>(s,t);
}
} // namespace tide