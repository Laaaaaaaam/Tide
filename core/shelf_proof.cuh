#pragma once
#include "experts.cuh"
using namespace tide;
// Force GPU eviction, loan reuse, promotion, pressure on the protected
// partition, and finally mixed GPU/CPU hits using real synthetic blocks.
TIDE_EXPORT int shelf_check(int policy,int count,Bytes raw,const float* x,const float* common,
                            const float* scales,float* output,U64* counters){
    try{
        require(policy>=0&&policy<=2&&count==7&&raw&&x&&common&&scales&&output&&counters,"shelf fixture");
        Queue q;
        auto f=std::make_unique<Ferry>(13,52,2,false);
        f->grain=2;
        auto& h=f->supply;h.lending=policy;
        require(f->capacity==8&&h.slots.size()==32,"shelf quota missing");
        Storage<float> source(D),shared(D),gate(1),act(K*F),down(K*D),out(D);
        Storage<Route> routes(1);
        Experts ex{};ex.gate=raw;ex.up=raw+32*GUStride;ex.down=raw+64*GUStride;
        upload(source,x,D*sizeof(float),q);upload(shared,common,D*sizeof(float),q);upload(gate,scales,sizeof(float),q);
        const int first[]={0,8,0,16,8,24,-1};
        for(int i=0;i<count;++i){
            Route selection{};
            for(int k=0;k<K;++k){
                selection.id[k]=first[i]<0?8*(k%4)+k/4:first[i]+k;
                selection.coeff[k]=float(k+1)/36.f;
            }
            upload(routes,&selection,sizeof(Route),q);
            f->open_frame(1,false);f->read_selection(q,routes,1);
            f->route(q,ex,0,1,source,act,down,shared,gate,routes,out);
            fetch(output+size_t(i)*D,out,D*sizeof(float),q);
            q.wait();f->settle(1);
            U64* row=counters+i*8;
            row[0]=f->tally.transferred;row[1]=h.fetched;row[2]=h.hits;
            row[3]=h.filled;row[4]=h.loaned;row[5]=h.loan_hits;row[6]=h.promotions;row[7]=h.recalls;
            require((h.hits+h.fetched)*ExpertBytes==f->tally.transferred,"shelf upload accounting");
        }
        f->recover();
        require(!h.loaned&&!h.filled&&std::all_of(h.slots.begin(),h.slots.end(),[](const auto& b){return b.key<0;}),"stale shelf after reset");
        return 0;
    }catch(const std::exception& e){std::fprintf(stderr,"%s\n",e.what());return 1;}
}
