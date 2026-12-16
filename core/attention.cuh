#pragma once
#include "mix.cuh"
#include "dispatch.hpp"
namespace tide {
// Logical context is not an allocation. Each layer owns a compact page
// directory and grows in 1024-token blocks shared by all heads.
constexpr int PageCells=1024, RowWidth=2*KV*HD, PoolCells=PageCells/4;
constexpr size_t KVPageBytes=size_t(PageCells)*RowWidth*sizeof(__half);
constexpr size_t IndexPageBytes=size_t(PoolCells)*IndexWidth*sizeof(float);
struct Address {__half* kv=nullptr;float* pool=nullptr;};
struct CellPage {
    Storage<__half> local;
    Storage<__half,true,true> mapped;
    Storage<float> compressed;
    Address addr;
    CellPage(bool remote,bool index){
        if(index)compressed.alloc(PoolCells*IndexWidth);
        if(remote){
            mapped.alloc(PageCells*RowWidth);
            void* p=nullptr;
            TIDE_GPU(HostGetDevicePointer(&p,mapped.p,0));
            addr.kv=static_cast<__half*>(p);
        }else{
            local.alloc(PageCells*RowWidth);addr.kv=local.p;
        }
        addr.pool=compressed.p;
    }
};
struct Memory {
    std::vector<std::unique_ptr<CellPage>> owned;
    std::vector<Address> host;
    Storage<Address> directory;
    Storage<float> tail;
    int limit=0,remote_pages=0;
    void reserve(int n){
        require(n>0&&n<=262144,"context bounds");
        limit=n;int count=(n+PageCells-1)/PageCells;
        directory.alloc(count);host.resize(count);owned.reserve(count);
        if(n>AttentionBudget)tail.alloc(8*IndexWidth);
    }
    void add(Stream q,bool remote){
        size_t id=owned.size();require(id<host.size(),"KV directory overflow");
        auto page=std::make_unique<CellPage>(remote,limit>AttentionBudget);
        host[id]=page->addr;upload(directory.p+id,&host[id],sizeof(Address),q);
        owned.push_back(std::move(page));if(remote)++remote_pages;
    }
    int coldest()const{
        for(int i=0;i<int(owned.size());++i)if(owned[i]->local.p)return i;
        return -1;
    }
    // Phase one makes a byte-exact copy from the old page. Keep all device
    // addresses unchanged until every layer has completed this transfer.
    void stage_retirement(Stream q,int old){
        require(old>=0&&old+1<int(owned.size())&&owned[old]->local.p&&owned.back()->mapped.p,"invalid KV retirement");
        fetch(owned.back()->mapped.p,owned[old]->local.p,KVPageBytes,q);
    }
    // The new page gets the retired device allocation. Index keys stay attached
    // to their logical token numbers and are never copied through host memory.
    void claim_recent(int old)noexcept{
        auto& prior=*owned[old];auto& current=*owned.back();
        prior.mapped.swap(current.mapped);prior.local.swap(current.local);
        std::swap(prior.addr.kv,current.addr.kv);
        host[old]=prior.addr;host[owned.size()-1]=current.addr;
    }
    void publish(Stream q){
        upload(directory.p,host.data(),owned.size()*sizeof(Address),q);
    }
    void drop_after(int count){
        while(int(owned.size())>count){
            if(owned.back()->mapped.p)--remote_pages;
            owned.pop_back();
        }
    }
    __half* row(int i)const{return host.at(i/PageCells).kv+size_t(i%PageCells)*RowWidth;}
    float* pool(int i)const{return host.at(i/PageCells).pool+size_t(i%PageCells/4)*IndexWidth;}
    size_t host_bytes()const{return size_t(remote_pages)*KVPageBytes;}
    size_t device_bytes()const{return (owned.size()-remote_pages)*KVPageBytes+(limit>AttentionBudget?owned.size()*IndexPageBytes:0);}
};
DEV const __half* kv_line(const Address* dir,int token){
    return dir[token/PageCells].kv+(token%PageCells)*RowWidth;
}
template<int N> DEV float block_max(float v){
    __shared__ float m[N/32];
    #pragma unroll
    for(int k=16;k>0;k/=2)v=fmaxf(v,TIDE_DOWN(v,k));
    if(!(threadIdx.x&31))m[threadIdx.x/32]=v;
    __syncthreads();
    if(threadIdx.x<32){
        float x=threadIdx.x<N/32?m[threadIdx.x]:-__int_as_float(0x7f800000);
        #pragma unroll
        for(int k=16;k>0;k/=2)x=fmaxf(x,TIDE_DOWN(x,k));
        if(!threadIdx.x)m[0]=x;
    }
    __syncthreads();float ret=m[0];__syncthreads();return ret;
}
template<int N> DEV float norm_rotate(const float* x,const float* weight,int pos){
    int i=threadIdx.x;
    float u=x[i];float inv=rsqrtf(group_sum<N>(u*u)/N+eps);
    u*=weight[i];
    if(i<64){
        int k=i^32;float companion=x[k]*weight[k];
        float theta=pos*exp2f((-23.253496664211536f/32.f)*float(i&31));
        float sn,cs;sincosf(theta,&sn,&cs);
        u=fmaf(cs,u,(i<32?-sn:sn)*companion);
    }
    return u*inv;
}
DEV void store_line(const float* k,const float* v,const float* kn,__half* page,int pos,int b){
    int i=threadIdx.x;
    page[b*HD+i]=__float2half(norm_rotate<HD>(k+b*HD,kn,pos));
    page[(b+KV)*HD+i]=__float2half(v[b*HD+i]);
}
__global__ void append_line(const float* k,const float* v,const float* kn,__half* page,int pos){
    store_line(k,v,kn,page,pos,blockIdx.x);
}
__global__ void prepare_attention(const float* q,const float* k,const float* v,
                                 const float* qn,const float* kn,float* normalized,__half* page,int pos){
    int h=blockIdx.x,i=threadIdx.x;
    if(h<Q)normalized[h*HD+i]=norm_rotate<HD>(q+h*HD*2,qn,pos);
    else store_line(k,v,kn,page,pos,h-Q);
}
__global__ void compress_index(const float* raw,const float* weight,float* pools,int pos){
    __shared__ float average[IndexWidth];
    int i=threadIdx.x;
    int window=((pos-3)&7)*IndexWidth+i;
    float a=(raw[window]+raw[window+IndexWidth])+(raw[window+2*IndexWidth]+raw[window+3*IndexWidth]);
    average[i]=a*.25f;__syncthreads();
    pools[i]=norm_rotate<IndexWidth>(average,weight,pos-3);
}
__global__ void rotate_index(const float* raw,const float* weight,float* out,int pos){
    int h=blockIdx.x;
    out[h*IndexWidth+threadIdx.x]=norm_rotate<IndexWidth>(raw+h*IndexWidth,weight,pos);
}
__global__ void rank_pools(const float* queries,const Address* pages,int length,float* scores){
    int h=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x&31;
    if(h>=length)return;
    auto pools=pages[h/PoolCells].pool+(h%PoolCells)*IndexWidth;
    float total=0;
    #pragma unroll
    for(int q=0;q<4;++q){
        float z=0;
        #pragma unroll
        for(int i=0;i<4;++i){
            int j=i*32+lane;
            z=fmaf(queries[q*IndexWidth+j],pools[j],z);
        }
        total+=fmaxf(warp_sum(z),0.f);
    }
    if(!lane)scores[h]=total*rsqrtf(float(IndexWidth));
}
// Rank only nonnegative QSA scores. Zero, negative zero and invalid negative
// inputs share a representation, so the threshold and final count agree.
DEV unsigned score_word(float x){return x>0.f?__float_as_uint(x):0u;}
DEV unsigned bit_threshold(const float* scores,int count){
    unsigned prefix=0,mask=0;
    int need=AttentionBudget/4;
    for(int i=30;i>=0;--i){
        unsigned bit=1u<<i;int votes=0;
        for(int j=threadIdx.x;j<count;j+=256){
            unsigned value=score_word(scores[j]);
            votes+=((value&mask)==prefix)&&((value&bit)!=0);
        }
        int yes=int(group_sum<256>(float(votes)));
        if(yes>=need)prefix|=bit;else need-=yes;
        mask|=bit;
    }
    return prefix;
}
// Four scans instead of 31 at large context. One independent histogram per
// logical warp, a descending prefix across bins, one winning digit per round.
// Radix only selects the threshold: no racing atomic determines tie order.
DEV unsigned byte_threshold(const float* scores,int count){
    __shared__ int hist[8][256],sums[8],target,remaining;
    int t=threadIdx.x,lane=t&31,warp=t>>5;
    unsigned prefix=0,mask=0;int need=AttentionBudget/4;
    for(int shift=24;shift>=0;shift-=8){
        #pragma unroll
        for(int r=0;r<8;++r)hist[r][t]=0;
        __syncthreads();
        for(int j=t;j<count;j+=256){
            unsigned score=score_word(scores[j]);
            if((score&mask)==prefix)atomicAdd(&hist[warp][(score>>shift)&255u],1);
        }
        __syncthreads();
        int votes=0;
        #pragma unroll
        for(int r=0;r<8;++r)votes+=hist[r][t];
        int suffix=votes;
        #pragma unroll
        for(int step=1;step<32;step<<=1){
            int other=TIDE_DOWN(suffix,step);
            if(lane+step<32)suffix+=other;
        }
        if(!lane)sums[warp]=suffix;
        __syncthreads();
        int above=suffix-votes;
        #pragma unroll
        for(int w=1;w<8;++w)if(w>warp)above+=sums[w];
        if(above<need&&need<=above+votes){target=t;remaining=need-above;}
        __syncthreads();
        prefix|=unsigned(target)<<shift;mask|=255u<<shift;need=remaining;
        __syncthreads();
    }
    return prefix;
}
DEV void ordered_pools(const float* scores,int count,int* selected,bool radix){
    constexpr int keep=AttentionBudget/4;
    int lane=threadIdx.x;
    unsigned prefix=radix?byte_threshold(scores,count):bit_threshold(scores,count);
    // Per-lane contiguous spans, followed by a block exclusive prefix.
    __shared__ int strict[256], equal[256];
    int a=lane*count/256,b=(lane+1)*count/256,above=0,ties=0;
    for(int j=a;j<b;++j){
        unsigned value=score_word(scores[j]);above+=value>prefix;ties+=value==prefix;
    }
    strict[lane]=above;equal[lane]=ties;__syncthreads();
    for(int k=1;k<256;k*=2){
        int left=lane>=k?strict[lane-k]:0;
        int same=lane>=k?equal[lane-k]:0;
        __syncthreads();
        strict[lane]+=left;equal[lane]+=same;
        __syncthreads();
    }
    int win=strict[lane]-above,eq=strict[255]+equal[lane]-ties;
    for(int j=a;j<b;++j){
        unsigned value=score_word(scores[j]);
        if(value>prefix)selected[win++]=j;
        if(value==prefix&&eq<keep)selected[eq++]=j;
    }
}
__global__ void filter_pools(const float* scores,int count,int* selected){
    ordered_pools(scores,count,selected,count>=4096);
}
DEV int page_index(int ix,int n,const int* selected){
    if(n<=AttentionBudget)return ix;
    return ix<AttentionBudget?4*selected[ix/4]+(ix&3):n-(n&3)+(ix-AttentionBudget);
}
// Materialize an exact token once for all query heads when any selected pages
// are backed by mapped RAM. The temporary span has at most 2051 rows.
__global__ void window_fetch(const Address* pages,int n,const int* selected,__half* compact){
    int row=blockIdx.x,token=page_index(row,n,selected);
    auto src=reinterpret_cast<const uint4*>(kv_line(pages,token));
    auto dst=reinterpret_cast<uint4*>(compact+row*RowWidth);
    dst[threadIdx.x]=src[threadIdx.x];
}
// Reuse only the immediately preceding query of the SAME layer and tile.
// Confirmed prefix K/V is append-only here. Tile boundaries (including a
// rollback, another request or another layer) always start with a fresh read.
struct RowWindow {
    Storage<__half> alternate;
    Storage<U64> index;
    U64 generation=0;
    void reserve(Stream q,int capacity){
        alternate.alloc(size_t(MaxAttended)*RowWidth);
        index.alloc((capacity+3)/4);index.zero(q);
    }
};
__global__ void mark_groups(const int* selected,U64* index,U64 generation){
    int rank=blockIdx.x*blockDim.x+threadIdx.x;
    index[selected[rank]]=window_label(generation,rank);
}
__global__ void overlap_fetch(const Address* pages,int n,const int* selected,__half* current,
                              const __half* prior,const U64* index,U64 generation){
    int row=blockIdx.x,token=page_index(row,n,selected);
    int reuse=prior_row(token,n-1,index,generation);
    auto src=reinterpret_cast<const uint4*>(reuse<0?kv_line(pages,token):prior+reuse*RowWidth);
    auto dst=reinterpret_cast<uint4*>(current+row*RowWidth);
    dst[threadIdx.x]=src[threadIdx.x];
}
__global__ void score_context(const float* q,const Address* pages,const __half* compact,int n,int count,const int* selected,float* dots){
    int h=blockIdx.y,lane=threadIdx.x&31,row=blockIdx.x*4+threadIdx.x/32;
    if(row>=count)return;
    const __half* line=compact?(compact+row*RowWidth):kv_line(pages,page_index(row,n,selected));
    const __half* key=line+(h/(Q/KV))*HD;
    float dot=0;
    #pragma unroll
    for(int j=0;j<8;++j){
        int i=lane+j*32;
        dot=fmaf(q[h*HD+i],__half2float(key[i]),dot);
    }
    float result=warp_sum(dot);
    if(!lane)dots[h*MaxAttended+row]=result*(1.f/16.f);
}
// A packed key serves several query heads. Register accumulators are
// independent, but the summation order inside each head stays unchanged.
template<int Heads>
__global__ void grouped_scores(const float* q,const Address* pages,const __half* compact,int n,int count,const int* selected,float* dots){
    static_assert((Q/KV)%Heads==0,"GQA group straddles K/V ownership");
    int first=blockIdx.y*Heads,lane=threadIdx.x&31,row=blockIdx.x*4+threadIdx.x/32;
    if(row>=count)return;
    const __half* line=compact?(compact+row*RowWidth):kv_line(pages,page_index(row,n,selected));
    const __half* key=line+(first/(Q/KV))*HD;
    float dot[Heads]{};
    #pragma unroll
    for(int j=0;j<HD/32;++j){
        int i=lane+j*32;
        float x=__half2float(key[i]);
        #pragma unroll
        for(int h=0;h<Heads;++h)dot[h]=fmaf(q[(first+h)*HD+i],x,dot[h]);
    }
    #pragma unroll
    for(int h=0;h<Heads;++h){
        float result=warp_sum(dot[h]);
        if(!lane)dots[(first+h)*MaxAttended+row]=result*(1.f/16.f);
    }
}
__global__ void weighted_context(const float* dots,const Address* pages,const __half* compact,int n,int count,const int* selected,
                                 const float* qfull,float* out){
    __shared__ float probabilities[MaxAttended];
    __shared__ const __half* rows[MaxAttended];
    int h=blockIdx.x,lane=threadIdx.x;
    const float* score=dots+h*MaxAttended;
    float peak=-__int_as_float(0x7f800000);
    for(int j=lane;j<count;j+=HD)peak=fmaxf(peak,score[j]);
    peak=block_max<HD>(peak);
    float denom=0;
    for(int j=lane;j<count;j+=HD){
        float z=expf(score[j]-peak);
        probabilities[j]=z;denom+=z;
        const __half* line=compact?(compact+j*RowWidth):kv_line(pages,page_index(j,n,selected));
        rows[j]=line+(KV+h/(Q/KV))*HD;
    }
    denom=group_sum<HD>(denom);
    float y=0;
    for(int j=0;j<count;++j)y=fmaf(probabilities[j],__half2float(rows[j][lane]),y);
    out[h*HD+lane]=y/denom*sig(qfull[(2*h+1)*HD+lane]);
}
inline void evaluate_rows(Stream q,const Memory& mem,int n,const float* qfull,float* qo,Scratch& t,
                          RowWindow* window=nullptr,int row=0,int width=1){
    int count=n<=AttentionBudget?n:AttentionBudget+(n&3);
    require(!mem.remote_pages||t.compact.p,"missing mapped KV scratch");
    __half* compact=mem.remote_pages?t.compact.p:nullptr;
    if(compact){
        bool shared=window&&width>1&&window->alternate.p;
        if(shared&&row){
            const __half* prior=(row&1)?t.compact.p:window->alternate.p;
            compact=(row&1)?window->alternate.p:t.compact.p;
            overlap_fetch<<<count,RowWidth/8,0,q>>>(mem.directory,n,t.selected,compact,prior,window->index,window->generation);
        }else window_fetch<<<count,RowWidth/8,0,q>>>(mem.directory,n,t.selected,compact);
        if(shared&&row+1<width&&n>AttentionBudget){
            ++window->generation;
            mark_groups<<<2,256,0,q>>>(t.selected,window->index,window->generation);
        }
    }
    if(count>=256)
        grouped_scores<4><<<dim3((count+3)/4,Q/4),128,0,q>>>(qo,mem.directory,compact,n,count,t.selected,t.dots);
    else
        score_context<<<dim3((count+3)/4,Q),128,0,q>>>(qo,mem.directory,compact,n,count,t.selected,t.dots);
    weighted_context<<<Q,HD,0,q>>>(t.dots,mem.directory,compact,n,count,t.selected,qfull,qo);
}
inline void attention(Stream q,const Attention& w,Memory& cache,int pos,Scratch& t){
    int n=pos+1;
    if(cache.limit>AttentionBudget){
        float* tail=cache.tail.p+(pos&7)*IndexWidth;
        bool pair=n>AttentionBudget&&t.panels.branch(q,t.in,1,w.ik,tail,w.iq,t.idx);
        if(!pair)mv(q,w.ik,t.in,tail);
        if(!(n&3))compress_index<<<1,IndexWidth,0,q>>>(cache.tail,w.ikn,cache.pool(pos),pos);
        if(n>AttentionBudget){
            if(!pair)mv(q,w.iq,t.in,t.idx);
            rotate_index<<<4,IndexWidth,0,q>>>(t.idx,w.iqn,t.a,pos);
            rank_pools<<<(n/4+3)/4,128,0,q>>>(t.a,cache.directory,n/4,t.pool_score);
            filter_pools<<<1,256,0,q>>>(t.pool_score,n/4,t.selected);
        }
    }
    if(!t.panels.branch(q,t.in,1,w.q,t.a,w.k,t.b,w.v,t.c)){
        mv(q,w.q,t.in,t.a);mv(q,w.k,t.in,t.b);mv(q,w.v,t.in,t.c);
    }
    prepare_attention<<<Q+KV,HD,0,q>>>(t.a,t.b,t.c,w.qn,w.kn,t.z,cache.row(pos),pos);
    evaluate_rows(q,cache,n,t.a,t.z,t);
    mv(q,w.out,t.z,t.out);
}
} // namespace tide
