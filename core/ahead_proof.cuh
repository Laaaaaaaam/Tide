#pragma once
#include "experts.cuh"
using namespace tide;

// Exercise the same router, authority check, D2H rendezvous, issue ordering,
// admission and update kernels as the trunk. The source is random test data.
TIDE_EXPORT int ahead_check(int enable,int grain,int count,const int* widths,const float* scores,
                            Bytes packed,const float* input,const float* shared_rows,const float* scale,
                            float* values,U64* stats){
    try{
        require(enable>=0&&enable<=1&&(grain==0||grain==2)&&count==16,"ahead dimensions");
        require(widths&&scores&&packed&&input&&shared_rows&&scale&&values&&stats,"null fixture");
        constexpr int N=4,Stride=D*K+D+K*F;
        Queue q;
        auto ferry=std::make_unique<Ferry>(26,0,2,false);
        auto& f=*ferry;
        require(f.capacity==16,"ahead fixture capacity");
        if(enable)require(f.enable_ahead(q,true),"missing directory");
        f.grain=grain;
        Storage<float> logits(N*E),in(N*D),common(N*D),gate(N),act(N*K*F),bank(N*K*D),out(N*D);
        Storage<Route> route(N);
        upload(in,input,N*D*sizeof(float),q);upload(common,shared_rows,N*D*sizeof(float),q);
        upload(gate,scale,N*sizeof(float),q);q.wait();
        Experts ex{};ex.gate=packed;ex.up=packed+32*GUStride;ex.down=packed+64*GUStride;
        std::array<Site,Population> report{};
        for(int i=0;i<count;++i){
            int n=widths[i];require(n>0&&n<=N,"bad fixture width");
            if(i==6&&enable){
                require(!f.enable_ahead(q,false)&&!f.directory,"directory disable");
                require(f.enable_ahead(q,true),"warm rebuild");
            }
            if(i==9)f.recover();
            if(i==14){
                int released=f.trim(1);
                require(released>=1&&f.capacity==0,"fixture trim");
            }
            f.dual=i!=8;
            const Site* lookup=n==1?f.earlier(0):nullptr;
            U64 old_hits=f.tally.hits,old_bytes=f.tally.transferred;
            auto before=f.ahead_stats;
            // Different poison in A and B makes a stale/omitted write visible.
            TIDE_GPU(MemsetAsync(act.p,enable?0xff:0x7f,act.size*sizeof(float),q));
            TIDE_GPU(MemsetAsync(bank.p,enable?0xff:0x7f,bank.size*sizeof(float),q));
            upload(logits,scores+i*N*E,n*E*sizeof(float),q);
            f.open_frame(n,n>1&&i==5);
            shortlist<<<n,E,0,q>>>(logits,route,lookup,f.capacity);
            f.read_selection(q,route,n);
            f.route(q,ex,0,n,in,act,bank,common,gate,route,out,Join{},lookup!=nullptr);
            auto base=values+size_t(i)*N*Stride;
            fetch(base,bank,n*K*D*sizeof(float),q);
            fetch(base+n*K*D,out,n*D*sizeof(float),q);
            fetch(base+n*K*D+n*D,act,n*K*F*sizeof(float),q);
            if(f.directory)fetch(report.data(),f.directory->label,sizeof(report),q);
            q.wait();
            f.settle(i==5?1:n);
            if(f.directory)for(int j=0;j<Population;++j)
                require(visible_site(report[j],f.capacity)==f.items[j].slot+1,"device map desynchronized");
            for(int row=0;row<n;++row)for(int j=0;j<K;++j){
                int id=f.picks.p[row].id[j];const float* source=scores+i*N*E+row*E;
                require(id>=0&&id<32,"unpacked rank");
                int rank=0;
                for(int k=0;k<E;++k)rank+=(source[k]>source[id]||(source[k]==source[id]&&k<id));
                require(rank==j,"winner order changed");
            }
            const auto& a=f.ahead_stats;
            U64* r=stats+12*i;
            r[0]=f.tally.hits-old_hits;r[1]=f.tally.transferred-old_bytes;
            r[2]=a.issued-before.issued;r[3]=a.hot-before.hot;r[4]=a.complete-before.complete;
            r[5]=a.mixed-before.mixed;r[6]=a.empty-before.empty;r[7]=a.descriptors-before.descriptors;
            r[8]=a.omitted-before.omitted;r[9]=a.edits-before.edits;r[10]=f.capacity;
            r[11]=a.setup;
            require(r[2]==U64(lookup!=nullptr)&&r[3]==r[0]*r[2]&&r[8]==sizeof(Band)*r[3],"metrics");
        }
        return 0;
    }catch(const std::exception& e){std::fprintf(stderr,"%s\n",e.what());return 1;}
}
