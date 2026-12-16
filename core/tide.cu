// Tide Core. One isolated execution context per instance; callers serialize its requests.
#include "weights.cuh"
#include "experts.cuh"
#include "wave.cuh"
#include <cstdio>
namespace tide {
struct LayerTrace {
    float entry[H],a[D],b[D],c[D],d[D];
    Route route;
    float exit[H];
};
static_assert(sizeof(LayerTrace)==(2*H+4*D+2*K)*sizeof(float),"trace layout");
struct Candidate {float v;int id;float probability;};
template<bool Final> __global__ void peak(const float* scores,const Candidate* bins,Candidate* result){
    __shared__ float maxes[8];__shared__ int keys[8];
    int lane=threadIdx.x;
    float best=-__int_as_float(0x7f800000);int key=V;
    if constexpr(Final){best=bins[lane].v;key=bins[lane].id;}
    else {
        for(int j=blockIdx.x*256+lane;j<V;j+=256*256){
            float x=scores[j];if(stronger(x,j,best,key)){best=x;key=j;}
        }
    }
    reduce_winner(best,key);
    if(!(lane&31)){maxes[lane/32]=best;keys[lane/32]=key;}
    __syncthreads();
    if(lane<32){
        best=lane<8?maxes[lane]:-__int_as_float(0x7f800000);
        key=lane<8?keys[lane]:V;reduce_winner(best,key);
        if(!lane){result[blockIdx.x].v=best;result[blockIdx.x].id=key;}
    }
}
// Compute the draft's normalized mass on device. No vocabulary vector is
// downloaded for calibration, and the target decision remains exact argmax.
__global__ void mass_blocks(const float* scores,const Candidate* winner,float* parts){
    float peak=winner->v,sum=0;
    for(int i=blockIdx.x*256+threadIdx.x;i<V;i+=256*256)sum+=expf(scores[i]-peak);
    sum=group_sum<256>(sum);
    if(!threadIdx.x)parts[blockIdx.x]=sum;
}
__global__ void mass_finish(const float* parts,Candidate* winner){
    float z=group_sum<256>(parts[threadIdx.x]);
    if(!threadIdx.x)winner->probability=1.f/z;
}
struct Bookmark {
    Storage<float> body;
    int pos=-1,last=-1,prev=-1;
};
// Optional capacity study, not a second forward pass. These cold counters
// ingest only the selected integer IDs, after the existing selection fence.
// They never hold tensor addresses or a route trace and never alter admission.
struct CapacityStudy {
    static constexpr int Levels=4;
    std::array<Residency,Levels> test{};
    U64 rows=0;
    CapacityStudy(){
        int i=0;
        for(int cap:{0,256,1024,2520})test[i++].initialize(cap,Policy::Settled);
    }
    void reset(){
        rows=0;
        for(auto& cache:test){cache.invalidate();cache.tally=Tally{};}
    }
    void open(int n,bool speculative){
        for(auto& cache:test)cache.open_frame(n,speculative);
    }
    void observe(int layer,const Route* r,int n){
        std::array<int,Slots> keys{};
        std::array<bool,E> seen{};
        for(int j=0;j<K*n;++j){
            int id=r[j/K].id[j%K];
            require(id>=0&&id<E,"invalid audit route");
            keys[j]=layer*E+id;
        }
        for(auto& cache:test)cache.visit(layer,keys.data(),n);
        for(int j=0;j<K*n;++j){
            int id=keys[j]%E;
            if(seen[id])continue;
            seen[id]=true;
            for(auto& cache:test)(void)cache.allocate(keys[j],j);
        }
    }
    void close(int keep){
        for(auto& cache:test)cache.settle(keep);
        rows+=keep;
    }
};
constexpr int Marks=2;
struct Engine {
    std::array<Bookmark,Marks> marks;
    GGUF weights,ple;
    Shape shape;
    std::unique_ptr<GGUF> side;
    int local_until=32768,host_kv_mb=0,allocated=0;
    U64 released_levels=0,retired_levels=0;
    int capacity,position=0,last=-1,prev=-1,forecasted=0,forecast_seed=-1;
    Queue q;
    std::unique_ptr<Dense> dense;
    std::unique_ptr<Future> future;
    std::array<Block,40> layers{};
    std::array<Memory,10> pages;
    Mat head;
    HC mixer;
    PLE gram;
    Tensor embedding,lookup;
    Storage<float> rnn,hidden,anticipated,logits;
    Storage<Candidate> bins;
    Host<Candidate> champion;
    Host<Byte> staging;
    Storage<Byte> gathered;
    std::unique_ptr<Ferry> ferry;
    std::unique_ptr<CapacityStudy> study;
    std::unique_ptr<Scratch> temp;
    std::unique_ptr<Tile> wave;
    float draft_mass=0;
    bool dirty=false,append_fast=true;
    U64 kv_only=0,full_history=0;
    size_t mark_words=0;
    U64 released_states=0;
    U64 wide_calls=0,wide_inputs=0,wide_fallbacks=0,wide_peak=0;
    U64 estimate=0,calls=0,proposals=0,tiles=0,rolled=0,discarded=0,verify_rows=0,prefill_rows=0;
    Engine(const string& trunk,const string& table,const string& draft,int ctx,int budget,int host=-1,int lanes=2,bool hints=false,int physical_mb=0,int local_tokens=32768,int spill_mb=0)
        :weights(trunk),ple(table),shape(weights,ple),capacity(ctx) {
        require(ctx>=1&&ctx<=262144&&budget>=-1&&budget<=16384,"context or resident budget out of range");
        require(local_tokens>=0&&local_tokens<=262144&&spill_mb>=0&&spill_mb<=6144,"invalid KV placement");
        local_until=local_tokens;host_kv_mb=spill_mb;
        require(weights.tensors.size()==(weights.joined?1053:1021)&&ple.tensors.size()==1,"unexpected weight sets");
        const GGUF* source=nullptr;
        if(!draft.empty()){
            if(draft==trunk){
                require(weights.joined,"model does not contain an MTP block");
                source=&weights;
            } else {
                side=std::make_unique<GGUF>(draft);
                if(side->joined){Shape verified(*side,ple);(void)verified;}
                else require(side->tensors.size()==31,"draft tensor count");
                source=side.get();
            }
        }
        embedding=weights.at("token_embd.weight",D,V,1,13);
        lookup=ple.at("per_layer_token_embd.weight",128,160003584,1,20);
        size_t available=0,total=0;TIDE_GPU(MemGetInfo(&available,&total));
        estimate=Dense::footprint(weights)+(source?Dense::footprint(*source,source->joined):0);
        estimate+=(10+int(bool(source)))*(KVPageBytes+sizeof(Address)*((ctx+PageCells-1)/PageCells)+
                    (ctx>AttentionBudget?IndexPageBytes+8*IndexWidth*sizeof(float):0));
        mark_words=RnnWords+H+(ctx>AttentionBudget?(10+int(bool(source)))*8*IndexWidth:0);
        estimate+=size_t(RnnWords)*4+mark_words*Marks*4+VerifyWidth*K*ExpertBytes+(48u<<20);
        estimate+=size_t(VerifyWidth-1)*RnnWords*4;
        if(host_kv_mb)estimate+=size_t(MaxAttended)*RowWidth*sizeof(__half)+size_t((ctx+3)/4)*sizeof(U64);
        if(physical_mb>0)available=std::min(available,size_t(physical_mb)<<20);
        if(budget<0){
            U64 margin=U64(physical_mb>0?2688:3584)<<20;
            U64 max_mb=available>estimate+margin?(available-estimate-margin)>>20:0;
            budget=int(std::min(U64(5632),max_mb/128*128));
        }
        estimate+=(size_t(budget)<<20);
        require(available>estimate+(1350u<<20),"insufficient GPU headroom for selected context and cache");
        dense=std::make_unique<Dense>(weights,q);
        for(int i=0;i<40;++i)layers[i]=dense->block(i);
        head=dense->get("output.weight",D,V,14);
        mixer=dense->mixer("output_hc_",false);
        gram=dense->ngram_weights();
        for(auto& a:pages)a.reserve(ctx);
        if(source)future=std::make_unique<Future>(*source,q,ctx);
        rnn.alloc(RnnWords);hidden.alloc(H);anticipated.alloc(H);logits.alloc(V);bins.alloc(256+Width);champion.alloc(Width);
        staging.alloc(4096);gathered.alloc(4096);
        temp=std::make_unique<Scratch>(ctx,host_kv_mb!=0);
        ferry=std::make_unique<Ferry>(budget,host,lanes,hints);
        wave=std::make_unique<Tile>();
        if(host_kv_mb)wave->window.reserve(q,ctx);
        reset();
    }
    ~Engine(){if(q.q)(void)TIDE_RT(StreamSynchronize)(q.q);}
    int level_count()const{return int(pages.size())+(future?1:0);}
    void truncate(int retain){
        for(auto& m:pages)m.drop_after(retain);
        if(future)future->kv.drop_after(retain);
        if(retain<allocated){released_levels+=allocated-retain;allocated=retain;}
    }
    // Synchronized only at a 1024-token boundary. No model state advances
    // until every layer (including MTP) has acquired its next physical page.
    void ensure_kv(int cells){
        require(cells>0&&cells<=capacity,"KV frontier");
        int levels=(cells+PageCells-1)/PageCells;
        if(allocated>=levels)return;
        q.wait();
        while(allocated<levels){
            size_t kv=level_count()*KVPageBytes;
            auto ram=WorkingSet::room();
            bool remote=host_kv_mb&&(allocated-pages[0].remote_pages)*PageCells>=local_until&&
                (pages[0].remote_pages+1)*kv<=(size_t(host_kv_mb)<<20)&&
                ram.ram>=8192+(kv>>20)&&ram.commit>=7168+(kv>>20);
            size_t reserve=(remote?0:kv)+(capacity>AttentionBudget?level_count()*IndexPageBytes:0);
            size_t available,total;TIDE_GPU(MemGetInfo(&available,&total));
            if(available<reserve+(2688u<<20)&&ferry->capacity){
                ferry->trim(256);TIDE_GPU(MemGetInfo(&available,&total));
            }
            require(available>=reserve+(1536u<<20),"insufficient GPU headroom for next KV block");
            try{
                for(auto& m:pages)m.add(q,remote);
                if(future)future->kv.add(q,remote);
                int old=remote&&local_until?pages[0].coldest():-1;
                if(old>=0){
                    for(auto& m:pages)m.stage_retirement(q,old);
                    if(future)future->kv.stage_retirement(q,old);
                    q.wait();
                    for(auto& m:pages)m.claim_recent(old);
                    if(future)future->kv.claim_recent(old);
                    for(auto& m:pages)m.publish(q);
                    if(future)future->kv.publish(q);
                    ++retired_levels;
                }
                ++allocated;
            }catch(...){
                q.wait();truncate(allocated);throw;
            }
        }
    }
    // Prefix snapshots and speculative journals are private scratch, not
    // model parameters. The original worst-case headroom estimate remains
    // reserved. Defer physical allocations until the first actual consumer.
    U64 bookmark_bytes()const{
        U64 bytes=0;
        for(const auto& m:marks)bytes+=m.body.size*sizeof(float);
        return bytes;
    }
    U64 optional_limit()const{
        return sizeof(float)*(mark_words*Marks+size_t(VerifyWidth-1)*RnnWords);
    }
    void release_state(Storage<float>& buffer){
        if(buffer.p){
            Storage<float> old;buffer.swap(old);
            released_states+=old.size*sizeof(float);
        }
    }
    void claim_state(Storage<float>& buffer,size_t words){
        if(buffer.size>=words)return;
        require(!ferry->width&&words&&words<=size_t(VerifyWidth-1)*RnnWords,"state growth outside barrier");
        q.wait();
        // Called only for an empty bookmark or an already settled tile.
        // Destroying an old journal first avoids a temporary double allocation.
        release_state(buffer);
        size_t available=0,total=0,bytes=words*sizeof(float);
        TIDE_GPU(MemGetInfo(&available,&total));
        if(available<bytes+(2688u<<20)&&ferry->capacity){
            ferry->trim(256);TIDE_GPU(MemGetInfo(&available,&total));
        }
        require(available>=bytes+(1536u<<20),"insufficient GPU headroom for optional state");
        buffer.alloc(words);
    }
    void reset(){
        for(auto& mark:marks)mark.pos=-1;
        position=forecasted=0;forecast_seed=prev=last=-1;
        rnn.zero(q);q.wait();
        if(dirty||ferry->width){ferry->recover();dirty=false;}
        if(study)study->reset();
        truncate(0);
        for(auto& m:marks)release_state(m.body);
        release_state(wave->recall);
        ferry->release();
        // Pages are append-only; neither score_context nor index ranking can see a future cell.
    }
    void mark(int slot,bool restore){
        require(slot>=0&&slot<Marks,"prefix slot");
        Bookmark& point=marks[slot];
        if(restore){
            require(point.pos>0&&point.pos<=position&&point.body.size==mark_words,"stale prefix");
            position=point.pos;last=point.last;prev=point.prev;
            forecasted=0;forecast_seed=-1;
            for(auto& m:marks)if(m.pos>position)m.pos=-1;
        } else {
            require(position>0,"no prompt to save");
            claim_state(point.body,mark_words);
            point.pos=position;point.last=last;point.prev=prev;
        }
        // Only append-only K/V rows before pos are valid; no K/V copy or branch
        // reference count is needed for left-prefix rewind. Preserve QSA ring tails.
        size_t cursor=0;
        auto transfer=[&](float* active,size_t count){
            float* snapshot=point.body.p+cursor;cursor+=count;
            require(cursor<=point.body.size,"prefix bounds");
            if(count)duplicate(restore?active:snapshot,restore?snapshot:active,count*sizeof(float),q);
        };
        transfer(rnn.p,rnn.size);transfer(hidden.p,hidden.size);
        for(auto& pg:pages)transfer(pg.tail.p,pg.tail.size);
        if(future)transfer(future->kv.tail.p,future->kv.tail.size);
        q.wait();
        if(restore){
            ferry->release();
            truncate((position+PageCells-1)/PageCells);
            for(auto& m:marks)if(m.pos<0)release_state(m.body);
        }
    }
    void load_input(int id,bool grams){
        require(id>=0&&id<V,"invalid input token");
        size_t width=embedding.bytes/embedding.rows;
        std::memcpy(staging.p,embedding.data+width*id,width);
        if(grams){
            auto ids=shape.indices(id,last,prev);
            for(int j=0;j<16;++j)std::memcpy(staging.p+2048+j*72,lookup.data+72*ids[j],72);
        }
        upload(gathered,staging.p,grams?2048+16*72:width,q);
    }
    int readout(const float* residual,const HC& hc,float* destination){
        Scratch& t=*temp;
        collapse(q,hc,residual,t);mv(q,head,t.in,logits);
        peak<false><<<256,256,0,q>>>(logits,nullptr,bins);
        peak<true><<<1,256,0,q>>>(nullptr,bins,bins.p+256);
        if(residual==anticipated.p){
            mass_blocks<<<256,256,0,q>>>(logits,bins.p+256,t.ax);
            mass_finish<<<1,256,0,q>>>(t.ax,bins.p+256);
        }
        fetch(champion.p,bins.p+256,sizeof(Candidate),q);
        if(destination)fetch(destination,logits,sizeof(float)*V,q);
        q.wait();
        Candidate c=champion.p[0];
        if(residual==anticipated.p){
            require(c.probability>=0&&c.probability<=1&&std::isfinite(c.probability),"bad draft mass");
            draft_mass=c.probability;
        }
        require(c.id>=0&&c.id<V&&std::isfinite(c.v),"invalid prediction");
        return c.id;
    }
    void future_step(int pos,const float* prior) {
        auto& w=*future;auto& t=*temp;
        gather(q,gathered,embedding.type,D,t.in);
        rms<<<1,256,0,q>>>(t.in,w.embedding_norm,t.norm,D,1);
        mv(q,w.embed,t.norm,t.a);
        rms<<<1,256,0,q>>>(prior,w.history_norm,t.norm,H,1);
        if(append_fast)mm(q,w.history,t.norm,t.b,4);
        else mv(q,w.history,t.norm,t.b,4);
        merge_input<<<H/256,256,0,q>>>(anticipated,t.b,t.a);
        collapse(q,w.block.pre,anticipated,t);
        attention(q,w.block.att,w.kv,pos,t);
        residual_contract(q,w.block.post,anticipated,t);
        auxiliary_moe(q,w.block.moe,t);
        scatter(q,anticipated,t);
    }
    int draft(int seed,int offset,float* raw){
        require(future&&position>0,"MTP disabled or missing target prefix");
        require(offset>=0&&offset<4&&offset==forecasted&&position-1+offset<capacity,"draft frontier");
        ferry->release();
        ensure_kv(position+offset);
        load_input(seed,false);
        if(!offset)forecast_seed=seed;
        future_step(position-1+offset,offset?anticipated.p:hidden.p);
        ++forecasted;++proposals;
        return readout(anticipated,future->final_mix,raw);
    }
    void layer(int index,LayerTrace* trace){
        Scratch& t=*temp;const Block& b=layers[index];
        if(index==1)ngrams(q,gram,gathered.p+2048,position,hidden,rnn.p+30*GDNWords,t);
        if(trace)fetch(trace->entry,hidden,sizeof(trace->entry),q);
        collapse(q,b.pre,hidden,t);
        if(trace)fetch(trace->a,t.in,sizeof(trace->a),q);
        if(index%4==3)attention(q,b.att,pages[index/4],position,t);
        else recurrent(q,b.recurrent,rnn.p+(index-index/4)*GDNWords,position,t);
        if(trace)fetch(trace->b,t.out,sizeof(trace->b),q);
        residual_contract(q,b.post,hidden,t);
        if(trace)fetch(trace->c,t.in,sizeof(trace->c),q);
        bool join=t.panels.enabled&&!trace;
        trunk_moe(q,b.moe,*ferry,index,t,join?hidden.p:nullptr,trace!=nullptr);
        if(study)study->observe(index,ferry->picks,1);
        if(!join)scatter(q,hidden,t);
        if(trace){
            fetch(trace->d,t.out,sizeof(trace->d),q);
            fetch(&trace->route,t.route,sizeof(Route),q);
            fetch(trace->exit,hidden,sizeof(trace->exit),q);
        }
    }
    int batch(const int* ids,int n,int mode,int* top){
        require(ids&&n>=1&&n<=Width&&position+n<=capacity&&mode>=0&&mode<=2,
                "tile bounds");
        require((mode==0||top!=nullptr),"missing tile result");
        const bool save=mode==2;
        require(!save||n<=VerifyWidth,"speculation is limited to four rows");
        if(n<=VerifyWidth)ferry->release();
        if(n==1){
            int value=step(ids[0],mode!=0,nullptr);
            if(mode)top[0]=value;
            return 1;
        }
        Tile& tile=*wave;
        int back=last,previous=prev;
        for(int j=0;j<n;++j){
            int id=ids[j];
            require(id>=0&&id<V,"invalid tile token");
            Byte* host=tile.staging.p+j*4096;
            size_t width=embedding.bytes/embedding.rows;
            std::memcpy(host,embedding.data+width*id,width);
            auto lookup_ids=shape.indices(id,back,previous);
            for(int k=0;k<16;++k)std::memcpy(host+2048+k*72,lookup.data+72*lookup_ids[k],72);
            previous=back;back=id;
        }
        ensure_kv(position+n);
        if(n>VerifyWidth){
            if(!ferry->borrow()){
                ++wide_fallbacks;
                // Before committing a row, adapt to the normal four-row path.
                // No draft, output score or device address is reused here.
                batch(ids,VerifyWidth,0,nullptr);
                batch(ids+VerifyWidth,n-VerifyWidth,mode,top?top+VerifyWidth:nullptr);
                return n;
            }
            ++wide_calls;wide_inputs+=n;wide_peak=Ferry::Extension;
        }
        if(save)claim_state(tile.recall,size_t(n-1)*RnnWords);
        upload(tile.input,tile.staging,n*4096,q);
        for(int j=0;j<n;++j)gather(q,tile.input.p+j*4096,embedding.type,D,tile.hc+j*H,4);
        ferry->open_frame(n,save);
        if(study)study->open(n,save);
        for(int layer=0;layer<LayerCount;++layer){
            const Block& w=layers[layer];
            if(layer==1){
                for(int j=0;j<n;++j){
                    ngrams(q,gram,tile.input.p+4096*j+2048,position+j,tile.hc+j*H,rnn.p+30*GDNWords,*temp);
                    if(save&&j+1<n)tile.journal(q,rnn,j,30*GDNWords,PleWords);
                }
            }
            tile.contract(q,w.pre,n);
            if(layer%4==3)tile.query(q,w.att,pages[layer/4],n,position,*temp);
            else tile.delta(q,w.recurrent,(layer-layer/4)*GDNWords,rnn,n,position,save);
            tile.contract(q,w.post,n,nullptr,true);
            tile.expert(q,w.moe,layer,*ferry,n);
            if(study)study->observe(layer,ferry->picks,n);
        }
        int keep=n;
        if(save){
            tile.contract(q,mixer,n);
            mm(q,head,tile.x,tile.logits,n);
            for(int j=0;j<n;++j){
                peak<false><<<256,256,0,q>>>(tile.logits+j*V,nullptr,bins);
                peak<true><<<1,256,0,q>>>(nullptr,bins,bins.p+256+j);
            }
            fetch(champion.p,bins.p+256,sizeof(Candidate)*n,q);
            q.wait();
            keep=1;
            for(int j=0;j<n;++j){
                const Candidate& c=champion.p[j];
                require(c.id>=0&&c.id<V&&std::isfinite(c.v),"invalid verifier output");
                top[j]=c.id;
                if(j+1<n){
                    if(top[j]==ids[j+1])++keep;
                    else break;
                }
            }
            if(keep<n){
                tile.rewind(q,rnn,keep);
                ++rolled;discarded+=n-keep;
            }
            verify_rows+=n;
        }else{
            if(mode==1)top[n-1]=readout(tile.hc+(n-1)*H,mixer,nullptr);
            prefill_rows+=n;
        }
        if(future){
            int first=(position==0||(forecasted&&forecast_seed==ids[0]))?1:0;
            if(append_fast){
                tile.history(q,*future,tile.input,embedding.type,position,first,keep,hidden.p);
                kv_only+=keep-first;
            }else for(int j=first;j<keep;++j){
                duplicate(gathered,tile.input.p+j*4096,2048,q);
                future_step(position+j-1,j?tile.hc+(j-1)*H:hidden.p);++full_history;
            }
        }
        duplicate(hidden,tile.hc+(keep-1)*H,H*sizeof(float),q);q.wait();
        ferry->settle(keep);
        if(study)study->close(keep);
        if(mode!=0)ferry->release();
        forecasted=0;forecast_seed=-1;
        position+=keep;calls+=keep;++tiles;
        for(int j=0;j<keep;++j){prev=last;last=ids[j];}
        return keep;
    }
    int step(int id,bool return_logits,float* destination,int last_layer=40,LayerTrace* trace=nullptr){
        require(position<capacity,"context full");
        ferry->release();
        ensure_kv(position+1);
        load_input(id,true);
        // Only the accepted input is committed to MTP. All speculative cells in
        // front of it are masked by position and replaced before their next use.
        if(future&&position>0&&!(forecasted&&forecast_seed==id)){
            if(append_fast){wave->history(q,*future,gathered,embedding.type,position,0,1,hidden.p);++kv_only;}
            else {future_step(position-1,hidden.p);++full_history;}
        }
        forecasted=0;forecast_seed=-1;
        gather(q,gathered,embedding.type,D,hidden.p,4);
        ferry->open_frame(1,false);
        if(study)study->open(1,false);
        for(int i=0;i<last_layer;++i)layer(i,trace?trace+i:nullptr);
        int token=0;
        if(return_logits)token=readout(hidden,mixer,destination);else q.wait();
        ferry->settle(1);
        if(study)study->close(1);
        ++position;++calls;prev=last;last=id;
        return token;
    }
};
template<class Fn> int mutate(Engine* e,Fn&& f){
    require(e&&!e->dirty,"missing instance or reset required");
    e->dirty=true;
    int result=f();
    e->dirty=false;
    return result;
}
static thread_local char err[512]={0};
template<class Fn> int attempt(Fn&& f) noexcept {
    err[0]=0;
    try{return f();}
    catch(const std::exception& ex){std::snprintf(err,sizeof(err),"%s",ex.what());return -1;}
    catch(...){std::snprintf(err,sizeof(err),"native failure");return -1;}
}
} // namespace tide
using namespace tide;
TIDE_EXPORT const char* tide_error(){return err;}
TIDE_EXPORT const char* tide_version(){
#ifdef __HIPCC__
    return "Tide Core 0.2.11 / HIP";
#else
    return "Tide Core 0.2.11 / CUDA";
#endif
}
TIDE_EXPORT Engine* tide_open(const char* path,const char* table,const char* side,int ctx,int cache_mb){
    Engine* e=nullptr;
    attempt([&](){require(path&&table,"missing model paths");e=new Engine(path,table,side?side:"",ctx,cache_mb);return 0;});
    return e;
}
TIDE_EXPORT Engine* tide_create(const char* path,const char* table,const char* side,int ctx,int cache_mb,
                                int host_mb,int lanes,int hint,int physical_mb,int local_tokens,int spill_mb){
    Engine* e=nullptr;
    attempt([&](){require(path&&table,"missing model paths");
        e=new Engine(path,table,side?side:"",ctx,cache_mb,host_mb,lanes,hint!=0,physical_mb,local_tokens,spill_mb);return 0;});
    return e;
}
TIDE_EXPORT void tide_close(Engine* e){delete e;}
TIDE_EXPORT int tide_policy(Engine* e,int mode,int audit){
    return attempt([&](){
        require(e&&!e->dirty&&e->calls==0&&mode>=0&&mode<=CountPolicies&&(audit==0||audit==1),"invalid or late cache policy");
        bool adaptive=mode==CountPolicies;
        auto fresh=audit?std::make_unique<CapacityStudy>():nullptr;
        e->ferry->select(adaptive?Policy::Legacy:Policy(mode),audit!=0,adaptive);
        e->study.swap(fresh);return mode;
    });
}
TIDE_EXPORT int tide_history(Engine* e,int enabled){
    return attempt([&](){
        require(e&&!e->dirty&&(enabled==0||enabled==1),"invalid auxiliary history setting");
        e->q.wait();e->append_fast=enabled!=0;return enabled;
    });
}
TIDE_EXPORT int tide_panels(Engine* e,int enabled){
    return attempt([&](){
        require(e&&!e->dirty&&(enabled==0||enabled==1),"invalid projection setting");
        e->q.wait();e->temp->panels.enabled=e->wave->panels.enabled=enabled!=0;return enabled;
    });
}
TIDE_EXPORT int tide_head(Engine* e){
    return attempt([&](){return mutate(e,[&](){
        require(e->position>0,"missing prefix for readout");
        return e->readout(e->hidden,e->mixer,nullptr);
    });});
}
// Read only the selected frontier. No new trunk, token, draft or KV entry.
TIDE_EXPORT int tide_scores(Engine* e,float* out,int length){
    return attempt([&](){
        require(e&&e->position>0&&out&&length==V,"invalid frontier readout");
        return mutate(e,[&](){return e->readout(e->hidden,e->mixer,out);});
    });
}
TIDE_EXPORT int tide_resident_first(Engine* e,int enabled){
    return attempt([&](){
        require(e&&!e->dirty&&(enabled==0||enabled==1),"invalid resident-first mode");
        return int(e->ferry->enable_ahead(e->q,enabled!=0));
    });
}
TIDE_EXPORT int tide_host_stage(Engine* e,int mode){
    return attempt([&](){
        require(e&&!e->dirty&&!e->calls&&mode>=0&&mode<=2,"invalid or late host staging mode");
        e->ferry->supply.lending=mode;
        return mode;
    });
}
TIDE_EXPORT int tide_shipping(Engine* e,int grain){
    return attempt([&](){
        require(e&&!e->dirty&&(grain==0||grain==2||grain==4||grain==8),"invalid shipping width");
        e->q.wait();e->ferry->grain=grain;return grain;
    });
}
TIDE_EXPORT int tide_overlap(Engine* e,int enabled){
    return attempt([&](){
        require(e&&(enabled==0||enabled==1),"invalid expert stream setting");
        e->q.wait();e->ferry->dual=enabled!=0;return enabled;
    });
}
TIDE_EXPORT int tide_give_back(Engine* e,int mb){
    return attempt([&](){
        require(e&&!e->dirty&&mb>=0&&mb<=32768,"invalid trim");
        e->q.wait();
        int extra=e->ferry->wide?int(Ferry::Extension>>20):0;
        e->ferry->release();
        // Zero explicitly ends an interrupted wide prefill, without shrinking cache.
        return extra+(mb>extra?e->ferry->trim(mb-extra):0);
    });
}
TIDE_EXPORT int tide_reset(Engine* e){return attempt([&](){require(e,"no engine");e->reset();return 0;});}
TIDE_EXPORT int tide_prefix(Engine* e,int slot,int restore){
    return attempt([&](){return mutate(e,[&](){e->mark(slot,restore!=0);return e->position;});});
}
TIDE_EXPORT int tide_batch(Engine* e,const int* ids,int n,int mode,int* top){
    return attempt([&](){return mutate(e,[&](){return e->batch(ids,n,mode,top);});});
}
TIDE_EXPORT int tide_step(Engine* e,int id,int output,float* logits){
    return attempt([&](){return mutate(e,[&](){return e->step(id,output!=0,logits);});});
}
TIDE_EXPORT float tide_mass(Engine* e){return e?e->draft_mass:0;}
TIDE_EXPORT int tide_draft(Engine* e,int id,int offset,float* logits){
    return attempt([&](){return mutate(e,[&](){return e->draft(id,offset,logits);});});
}
TIDE_EXPORT int tide_trace(Engine* e,const int* ids,int count,int depth,LayerTrace* records){
    return attempt([&](){
        require(e&&ids&&records&&count>0&&count<=8&&depth>0&&depth<=40&&count<=e->capacity,"trace bounds");
        e->reset();
        for(int i=0;i<count;++i)e->step(ids[i],false,nullptr,depth,records+i*depth);
        e->reset();return 0;
    });
}
TIDE_EXPORT int tide_stats(Engine* e,U64* out,int n){
    return attempt([&](){
        require(e&&out&&n>=99,"statistics size");
        const auto& a=e->ferry->ahead_stats;
        const auto& s=e->ferry->tally;
        const auto& h=e->ferry->supply;
        const auto& p=e->temp->panels;const auto& tile=e->wave->panels;
        U64 values[]={e->calls,e->proposals,U64(e->position),e->estimate,U64(e->ferry->capacity),U64(e->ferry->fill),
            s.requests,s.hits,s.admitted,s.evicted,s.bypassed,s.transferred,s.repeated,e->tiles,e->rolled,e->discarded,e->verify_rows,e->prefill_rows,
            U64(h.slots.size()),U64(h.filled+h.loaned),h.hits,h.insertions,h.replaced,h.fetched,h.parallel,h.hinted,h.wall_ns,h.shrinks,e->ferry->trimmed_mb,
            U64(e->allocated),U64(e->level_count()*e->pages[0].device_bytes()),U64(e->level_count()*e->pages[0].host_bytes()),e->released_levels,s.bands,s.split,s.early,
            s.credits,s.discarded_votes,s.unconfirmed,U64(e->ferry->policy),U64(e->ferry->auditing),
            e->ferry->count(Policy::Legacy),e->ferry->count(Policy::Settled),e->ferry->count(Policy::Recent),e->retired_levels,
            U64(e->ferry->selecting),U64(e->ferry->pilot_completed),e->ferry->sampled,
            e->ferry->observed[0],e->ferry->observed[1],e->ferry->observed[2],e->kv_only,e->full_history,
            U64(e->ferry->grain),e->ferry->shipping_plans,e->ferry->shipping_groups,e->ferry->shipping_batches,h.early_jobs,
            U64(p.enabled),p.calls+tile.calls,p.combined+tile.combined,p.saved+tile.saved,
            e->optional_limit(),e->bookmark_bytes(),U64(e->wave->recall.size*sizeof(float)),e->released_states,
            e->wave->striped_tiles,e->wave->striped_rows,e->wide_calls,e->wide_inputs,e->wide_fallbacks,
            U64(e->ferry->wide?Ferry::Extension:0),e->wide_peak,
            e->study?e->study->rows:0,
            e->study?e->study->test[0].loads():0,e->study?e->study->test[1].loads():0,
            e->study?e->study->test[2].loads():0,e->study?e->study->test[3].loads():0,
            p.lifts+tile.lifts,p.residual_norms+tile.residual_norms,p.expert_joins+tile.expert_joins,
            U64(h.lending),U64(h.loaned),h.loans,h.loan_hits,h.promotions,h.recalls,
            a.scalar,a.issued,a.hot,a.complete,a.mixed,a.empty,
            a.descriptors,a.omitted,a.edits,a.setup,
            e->ferry->directory?e->ferry->directory->memory():0,U64(bool(e->ferry->directory))};
        static_assert(sizeof(values)/sizeof(U64)==99,"statistics ABI");
        std::copy_n(values,99,out);return 0;
    });
}