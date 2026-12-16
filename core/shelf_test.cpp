// Synthetic residency test, no model or GPU. Every simulated host slot
// has a real byte array, but its payload is only a deterministic key tag.
#include "gguf.hpp"
#include <iostream>
#include <fstream>
#include <numeric>
#include <random>
namespace tide {
using Byte=unsigned char;
constexpr int Width=8,LayerCount=40,K=8,E=256;
}
#include "shelf.hpp"
using namespace tide;
// The pre-loan reference is independent of the new space manager.
struct Ordinary {
    struct Bin{int key=-1;Byte* address=nullptr;};
    std::vector<Bin> slots;
    int hand=0,filled=0,loaned=0;
    U64 hits=0,insertions=0,replaced=0,loans=0,recalls=0,promotions=0,loan_hits=0;
    int lending=0;
    void begin(Ledger&,int,int){}
    void clear(){filled=hand=0;for(auto& s:slots)s.key=-1;}
    Byte* landing(Ledger& table,int key,U64 now,bool saturated,Byte* temporary,Policy policy){
        auto& item=table[key];
        if(item.host>=0){++hits;return slots[item.host].address;}
        if(slots.empty()||!saturated||(item.weight<U32(policy==Policy::Legacy?2:2*Credit)&&item.slot>=0))return temporary;
        int chosen=-1;
        if(filled<(int)slots.size())chosen=filled++;
        else {
            U32 lowest=UINT32_MAX;
            for(int k=0;k<24;++k){
                int slot=hand++;if(hand==int(slots.size()))hand=0;
                auto& old=table[slots[slot].key];
                if(old.last==now)continue;
                U32 value=old.slot>=0?0:1+worth(old,now,policy);
                if(value<lowest){lowest=value;chosen=slot;}
            }
            if(lowest>item.weight+1)return temporary;
        }
        if(chosen<0)return temporary;
        auto& target=slots[chosen];
        if(target.key>=0){table[target.key].host=-1;++replaced;}
        target.key=key;item.host=chosen;++insertions;
        return target.address;
    }

};
static constexpr int Tag=32;
using Payload=std::array<Byte,Tag>;
Byte value(int key,int pos){return Byte((key*11+pos*17+(key/256)*(pos+101))&255);}
struct Record {
    int k;
    Byte* address;
    bool read;
};
using RouteKeys=std::array<int,Slots>;
struct Total { U64 reads=0,reused=0,uploads=0,loans=0,hits=0,promotions=0,recalls=0,changes=0; };
template<class Book>struct Model {
    Residency device;
    Book host;
    std::vector<Payload> shelves;
    std::array<Payload,Slots> staging{};
    U64 reads=0,uploads=0;
    Model(int gpu,int cpu,int mode,Policy policy):shelves(cpu){
        device.initialize(gpu,policy);
        host.lending=mode;
        for(auto& address:shelves)host.slots.push_back({-1,address.data()});
    }
    void reset(){host.clear();device.invalidate();validate();}
    void open(int n,bool verify){device.open_frame(n,verify);}
    void validate(){
        int count=int(shelves.size());
        require(host.filled>=0&&host.loaned>=0&&host.filled+host.loaned<=count,"host partition");
        std::vector<bool> in_use(count);
        for(int i=0;i<count;++i){
            auto& slot=host.slots[i];
            std::ptrdiff_t p=(reinterpret_cast<std::uintptr_t>(slot.address)-reinterpret_cast<std::uintptr_t>(shelves.data()))/Tag;
            require(p>=0&&p<count&&shelves[p].data()==slot.address&&!in_use[p],"physical alias");
            in_use[p]=true;
            bool valid=i<host.filled||i>=count-host.loaned;
            if(valid){
                require(slot.key>=0&&device.items[slot.key].host==i,"reverse slot");
                for(int k=0;k<Tag;++k)require(slot.address[k]==value(slot.key,k),"retained tag corrupted");
            }else require(slot.key==-1,"uncleared loan");
        }
        for(int k=0;k<Population;++k){
            int slot=device.items[k].host;
            require(slot==-1||(slot>=0&&slot<count&&host.slots[slot].key==k),"reverse owner");
        }
    }
    std::array<int,Slots> run(int layer,int n,const RouteKeys& keys){
        host.begin(device.items,n*K,device.capacity);
        device.visit(layer,keys.data(),n);
        std::array<int,Slots> result{};
        std::array<Record,Slots> queue{};
        std::array<bool,E> seen{};
        int live=0;
        for(int j=0;j<n*K;++j){
            int k=keys[j],id=k%E;
            if(seen[id])continue;
            seen[id]=true;
            auto& item=device.items[k];
            bool present=item.slot>=0;
            device.allocate(k,j);
            if(present)continue;
            bool read=item.host<0;
            Byte* pointer=host.landing(device.items,k,device.clock,device.fill==device.capacity,staging[j].data(),device.policy);
            queue[live++]={k,pointer,read};
            ++uploads;reads+=read?1:0;
            result[j]=read?2:1;
        }
        // Complete late reads in reverse order, verify all DMA sources
        // only after the final metadata swap and upload preparation.
        for(int j=live-1;j>=0;--j)if(queue[j].read)
            for(int k=0;k<Tag;++k)queue[j].address[k]=value(queue[j].k,k);
        for(int j=0;j<live;++j){
            for(int i=0;i<j;++i)require(queue[i].address!=queue[j].address,"in-flight host alias");
            for(int k=0;k<Tag;++k)require(queue[j].address[k]==value(queue[j].k,k),"wrong DMA source");
        }
        return result;
    }
    void close(int keep){device.settle(keep);validate();}
};
template<class A,class B>void same_primary(const A& a,const B& b){
    require(a.device.fill==b.device.fill&&a.device.hand==b.device.hand&&a.device.resident==b.device.resident,"device map changed");
    require(a.host.filled==b.host.filled&&a.host.hand==b.host.hand&&a.host.insertions==b.host.insertions&&a.host.replaced==b.host.replaced,"primary changed");
    for(int j=0;j<a.host.filled;++j)require(a.host.slots[j].key==b.host.slots[j].key,"primary key changed");
    require(a.uploads==b.uploads&&a.reads>=b.reads,"extra read or changed upload");
}
void stress(int gpu,int cpu,Policy policy,int kind,std::array<Total,3>& totals,U64& groups){
    auto base=std::make_unique<Model<Ordinary>>(gpu,cpu,0,policy);
    std::array<std::unique_ptr<Model<Shelf>>,3> variants;
    for(int v=0;v<3;++v)variants[v]=std::make_unique<Model<Shelf>>(gpu,cpu,v,policy);
    std::mt19937 rng(20261215u+U32(kind));
    for(int t=0;t<38;++t){
        if(t==24){
            base->device.trim_to(gpu/2);
            for(auto& x:variants)x->device.trim_to(gpu/2);
        }
        if(t==31){base->reset();for(auto& x:variants)x->reset();}
        int n=t<6?8:t<14?4:1+int(rng()%4);
        bool check=t>=14&&(t&1)&&n>1;
        int keep=check?1+int(rng()%n):n;
        base->open(n,check);for(auto& x:variants)x->open(n,check);
        for(int l=0;l<LayerCount;++l){
            RouteKeys keys{};
            for(int j=0;j<n;++j){
                std::array<bool,E> selected{};
                for(int k=0;k<K;++k){
                    int id;
                    do{
                        int hot=kind==0?256:kind==1?32:96;
                        int range=(rng()%10<8)?hot:E;
                        id=(int(rng()%range)+l*11+(kind==2?t/8*7:0))%E;
                    }while(selected[id]);
                    selected[id]=true;keys[j*K+k]=l*E+id;
                }
            }
            auto oracle=base->run(l,n,keys);
            for(int v=0;v<3;++v){
                auto alt=variants[v]->run(l,n,keys);
                for(int k=0;k<K*n;++k){
                    require(alt[k]==oracle[k]||(v&&oracle[k]==2&&alt[k]==1),"non-monotonic cache change");
                    if(alt[k]!=oracle[k])++totals[v].changes;
                }
            }
            ++groups;
        }
        base->close(keep);
        for(auto& x:variants){x->close(keep);same_primary(*base,*x);}
    }
    for(int v=0;v<3;++v){
        auto& x=*variants[v];auto& dst=totals[v];auto& h=x.host;
        require(x.reads+h.hits==x.uploads&&x.reads+h.loan_hits==base->reads,"host accounting");
        dst.reads+=x.reads;dst.uploads+=x.uploads;dst.loans+=h.loans;dst.hits+=h.loan_hits;
        dst.promotions+=h.promotions;dst.recalls+=h.recalls;
    }
}
int main(){
    try{
        std::array<Total,3> totals{};
        U64 groups=0;int trials=0;
        for(auto p:std::array<std::pair<int,int>,8>{{{0,0},{0,96},{13,16},{48,65},{256,96},{1024,128},{2520,288},{2599,640}}})
        for(int policy=0;policy<3;++policy)for(int kind=0;kind<3;++kind){
            stress(p.first,p.second,Policy(policy),kind,totals,groups);++trials;
        }
        std::ofstream f("shelf.json");
        f<<"{\"simulated\":true,\"groups\":"<<groups<<",\"cases\":"<<trials<<",\"modes\":[";
        for(int j=0;j<3;++j){
            auto& t=totals[j];
            require(t.changes==t.hits&&t.uploads==totals[0].uploads&&t.hits+t.reads==totals[0].reads,"counter mismatch");
            if(j)require(t.promotions&&t.recalls&&t.hits,"no opportunity covered");
            if(j)f<<",";
            f<<"{\"mode\":"<<j<<",\"uploads\":"<<t.uploads<<",\"reads\":"<<t.reads<<",\"borrowed\":"<<t.loans
              <<",\"avoided\":"<<t.hits<<",\"promoted\":"<<t.promotions<<",\"recalled\":"<<t.recalls<<"}";
            std::cout<<j<<" simulated cold reads "<<t.reads<<" avoided "<<t.hits<<" uploads "<<t.uploads<<"\n";
        }
        f<<"]}";f.close();require(bool(f),"write failure");
        return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
}
