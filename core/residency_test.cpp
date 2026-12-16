// No model, GPU runtime or file data. Deterministic policy and inverse-map checks.
#include <stdexcept>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <array>
#include <vector>
#include <memory>
#include <algorithm>
namespace tide {
using U32=std::uint32_t;using U64=std::uint64_t;
using Bytes=const unsigned char*;
constexpr int LayerCount=40,E=256,K=8,Width=4,AttentionBudget=2048;
inline void require(bool ok,const char* message){if(!ok)throw std::runtime_error(message);}
}
#include "residency.hpp"
#include "dispatch.hpp"
using namespace tide;
struct Random {
    U32 seed;
    int draw(int n){
        seed^=seed<<13;seed^=seed>>17;seed^=seed<<5;
        return int(seed%U32(n));
    }
};
// Explicit independent implementation of the 0.2.3 integer decision rule.
struct Reference {
    struct Cell{int rank=0,slot=-1,seen=0;};
    std::vector<Cell> keys=std::vector<Cell>(Population);
    std::vector<int> map;int time=0,next=0,fill=0;
    U64 copies=0;
    Reference(int n):map(n,-1){}
    int heat(int key)const{return keys[key].rank>>std::min(15,(time-keys[key].seen)/640);}
    void see(int* refs,int n){
        time+=n;
        for(int j=0;j<n*K;++j){
            auto& cell=keys[refs[j]];
            cell.rank=std::min(32767,heat(refs[j])+1);cell.seen=time;
        }
    }
    int place(int key,int guest){
        if(keys[key].slot>=0)return keys[key].slot;
        ++copies;int slot=-1;
        if(fill<(int)map.size())slot=fill++;
        else if(!map.empty()){
            int least=99999;
            for(int k=0;k<16;++k){
                int j=next;next=(next+1)%int(map.size());
                if(keys[map[j]].seen!=time&&heat(map[j])<least){least=heat(map[j]);slot=j;}
            }
            if(least>keys[key].rank)slot=-1;
        }
        if(slot<0)return int(map.size())+guest;
        if(map[slot]>=0)keys[map[slot]].slot=-1;
        map[slot]=key;keys[key].slot=slot;return slot;
    }
    void cut(int n){
        for(int j=n;j<fill;++j)keys[map[j]].slot=-1;
        map.resize(n);fill=std::min(n,fill);next=0;
    }
};
void inverse(const Residency& r){
    for(int i=0;i<r.fill;++i)require(r.items[r.resident[i]].slot==i,"slot reverse mapping");
    for(int key=0;key<Population;++key){
        int id=r.items[key].slot;
        require(id==-1||(id>=0&&id<r.fill&&r.resident[id]==key),"key reverse mapping");
    }
}
struct Observation{int key;U32 before;U64 stamp;};
struct Case{U64 classic,settled,recent,visits,commits,discard,unconfirmed;};
Case test(int capacity,int pattern,bool shrink){
    auto r=std::make_unique<Choice>();r->initialize(capacity,Policy::Settled);r->select(Policy::Settled,true);
    auto& old=*r->rivals[0];Reference oracle(capacity);
    Random random{U32(14011+pattern*59)};
    U64 visits=0,committed=0,rejected=0,clock=0;
    for(int turn=0;turn<64;++turn){
        if(shrink&&(turn==23||turn==49)){int left=r->capacity/3;r->trim_to(left);oracle.cut(left);}
        int n=turn<8?4:1+random.draw(4);
        bool test=turn>=8&&n>1;
        int keep=test&&random.draw(100)<(pattern==1?90:50)?1+random.draw(n-1):n;
        r->open_frame(n,test);
        std::vector<Observation> disallowed;
        for(int l=0;l<LayerCount;++l){
            std::array<int,Slots> refs{};std::array<bool,E> trusted{};
            for(int j=0;j<n;++j){
                std::array<bool,E> used{};
                for(int h=0;h<K;++h){
                    int key;
                    do{
                        if(pattern==2)key=random.draw(E);
                        else if(j>=keep&&random.draw(100)<85)key=128+random.draw(128);
                        else if(h<3)key=random.draw(6);
                        else if(h<7)key=6+((turn/(pattern==1?7:29))*24+random.draw(24))%120;
                        else key=random.draw(E);
                    }while(used[key]);
                    used[key]=true;refs[j*K+h]=l*E+key;
                    if(j<keep)trusted[key]=true;
                }
            }
            for(int j=0;j<K*n;++j){
                int key=refs[j];const auto& a=r->items[key];
                if(!trusted[key%E])disallowed.push_back({key,a.weight,a.last});
            }
            r->visit(l,refs.data(),n);oracle.see(refs.data(),n);
            std::array<bool,E> done{};std::array<int,Slots> slots{};
            int count=0;
            for(int j=0;j<K*n;++j){
                int key=refs[j];
                if(done[key%E])continue;
                done[key%E]=true;++visits;
                int expected=oracle.place(key,j),actual=r->allocate(key,j);
                require((expected<old.capacity?expected:-1)==old.items[key].slot,"legacy slot mismatch");
                require(actual>=0&&actual<r->capacity+Slots,"scratch bound");
                for(int k=0;k<count;++k)require(slots[k]!=actual,"in-flight victim");
                slots[count++]=actual;
            }
        }
        r->settle(keep);clock+=U64(keep)*LayerCount;
        if(test){committed+=keep*K*LayerCount;rejected+=(n-keep)*K*LayerCount;}
        for(const auto& o:disallowed){
            auto& cell=r->items[o.key];
            require(cell.weight==o.before&&cell.last==o.stamp,"rejected credit");
        }
        require(r->clock==clock,"credit clock mismatch");
        require(r->count(Policy::Legacy)==oracle.copies,"legacy traffic mismatch");
        require(r->tally.credits==committed&&r->tally.discarded_votes==rejected,"journal totals");
        inverse(*r);inverse(old);inverse(*r->rivals[2]);
    }
    Case result{old.loads(),r->loads(),r->count(Policy::Recent),visits,committed,rejected,r->tally.unconfirmed};
    r->open_frame(4,true);r->invalidate();
    require(!r->width&&!r->fill&&!r->pending,"failed reset");inverse(*r);
    return result;
}
int pilot(bool churn,bool audit){
    auto r=std::make_unique<Choice>();r->initialize(320,Policy::Legacy);
    r->select(Policy::Legacy,audit,true);
    for(int tile=0;tile<48;++tile){
        r->open_frame(4,false);
        for(int layer=0;layer<LayerCount;++layer){
            std::array<int,Slots> ids{};
            for(int j=0;j<Slots;++j)ids[j]=layer*E+(churn?K*(tile/4):0)+j%K;
            r->visit(layer,ids.data(),4);
            for(int j=0;j<K;++j)r->allocate(ids[j],j);
        }
        auto saved=r->resident;
        r->settle(4);inverse(*r);
        require(saved==r->resident,"pilot migrated physical ownership");
    }
    require(r->pilot_completed&&!r->selecting&&r->sampled==160,"pilot bounds");
    for(auto& trial:r->rivals)require(bool(trial)==audit,"shadow lifetime");
    if(!churn)require(r->policy==Policy::Legacy,"switched on no evidence");
    else require(r->policy!=Policy::Legacy,"ignored stable winner");
    std::printf("pilot churn=%d: %llu / %llu / %llu -> %d\n",int(churn),r->observed[0],r->observed[1],r->observed[2],int(r->policy));
    return int(r->policy);
}
// Production descriptor planning must produce an exact partition with no
// duplicate GPU writes and no missed top-K slot, including width-one decode.
int bands(){
    Random rng{272524};int checks=0;
    for(int n=1;n<=Width;++n)for(int overlap:{0,1,4,7,8})
    for(int ready:{0,1,8,16,31,32})for(int repeat=0;repeat<20;++repeat){
        std::array<int,Slots> ids{};
        std::array<unsigned char,E> memory{};
        std::array<bool,E> live{},addressed{},selected{};
        std::array<int,E> values{};
        std::array<Band,Slots> plan{};
        std::array<int,Slots> visits{};
        int unique=0,present=0;
        for(int j=0;j<E;++j)values[j]=j;
        for(int j=0;j<E;++j)std::swap(values[j],values[rng.draw(E)]);
        for(int j=0;j<Slots;++j)live[values[j]]=j<ready;
        for(int i=0;i<n;++i){
            for(int k=0;k<K;++k){
                int local=k<overlap?k:i*K+k;
                int id=values[local];ids[i*K+k]=E*39+id;
                if(!selected[id]){selected[id]=true;++unique;present+=int(live[id]);}
            }
            for(int j=0;j<K;++j)std::swap(ids[i*K+j],ids[i*K+rng.draw(K)]);
        }
        auto groups=plan_groups(plan.data(),ids.data(),n,[&](int j,int id){
            require(!addressed[id]&&ids[j]%E==id,"duplicate source access");
            addressed[id]=true;return Destination{memory.data()+id,live[id]};
        });
        require(groups.total==unique&&groups.ready==present,"ready group count");
        for(int i=0;i<unique;++i){
            auto& group=plan[i];
            int key=int(group.data-memory.data());
            require(live[key]==(i<present)&&group.used>0&&group.used<=n,"group placement");
            for(int k=0;k<group.used;++k){
                int j=group.slot[k];
                require(j>=0&&j<n*K&&key==ids[j]%E&&++visits[j]==1,"misdirected lane");
                if(k)require(group.slot[k-1]/K<j/K,"unordered lane");
            }
        }
        for(int j=0;j<n*K;++j)require(visits[j]==1,"missed lane");
        ++checks;
    }
    return checks;
}
// An exact reverse index into the prior materialized window, not an eviction
// policy. Compare the real compact lookup to independent explicit token lists.
struct WindowCases {int rows=0;U64 reads=0,hits=0;};
WindowCases windows(){
    WindowCases score;Random rng{526582};
    std::vector<U64> tags(65536);U64 generation=0;
    std::vector<int> map(262144,-1),prev;
    for(int base:{1,8,1019,1024,2044,2045,2046,2047,2048,2049,2050,2051,2052,2664,4093,8192,16382,65536,262141})
    for(int width=1;width<=Width;++width)for(int kind=0;kind<5;++kind){
        for(int j=0;j<width;++j){
            int n=base+j,count=n/4;
            std::vector<int> entries,picks;
            if(n<=AttentionBudget)for(int i=0;i<n;++i)entries.push_back(i);
            else{
                std::vector<bool> used(count);
                for(int i=0;i<512;++i){
                    int group=kind==0?i:kind==1?count-1-i:kind==2?(j%2?i:count-1-i):
                        kind==3?rng.draw(count):(j*23+7+i*13)%count;
                    while(used[group])group=(group+1)%count;
                    used[group]=true;picks.push_back(group);
                    for(int k=0;k<4;++k)entries.push_back(4*group+k);
                }
                for(int i=4*count;i<n;++i)entries.push_back(i);
            }
            for(int token:entries){
                int row=j?prior_row(token,n-1,tags.data(),generation):-1;
                require(row==(j?map[token]:-1),"stale or missed compact row");
                if(row>=0){require(prev.at(row)==token,"different context token");++score.hits;}
                ++score.reads;
            }
            if(j+1<width&&n>AttentionBudget){
                ++generation;
                for(int i=0;i<512;++i)tags[picks[i]]=window_label(generation,i);
            }
            for(int old:prev)map[old]=-1;
            prev.swap(entries);
            for(int i=0;i<int(prev.size());++i)map[prev[i]]=i;
            ++score.rows;
        }
    }
    return score;
}
int main(){
    try{
        std::ofstream f("residency.json");f<<"{\"synthetic\":true,\"cases\":[";
        int n=0;
        for(int mask:{0,1,8,128,512,1216,2520,3480})for(int kind=0;kind<3;++kind)for(bool cut:{false,true}){
            auto c=test(mask,kind,cut);
            if(n++)f<<",\n";
            f<<"{\"capacity\":"<<mask<<",\"pattern\":"<<kind<<",\"shrink\":"<<int(cut)
             <<",\"legacy\":"<<c.classic<<",\"settled\":"<<c.settled<<",\"recent\":"<<c.recent
             <<",\"visits\":"<<c.visits<<",\"commits\":"<<c.commits<<",\"rejected\":"<<c.discard
             <<",\"unconfirmed\":"<<c.unconfirmed<<"}";
            if(mask==2520&&!cut)std::printf("synthetic pattern %d: %llu -> %llu / %llu loads\n",kind,c.classic,c.settled,c.recent);
        }
        int stable=pilot(false,false),moved=pilot(true,false);
        require(moved==pilot(true,true),"audit changed policy choice");
        int plans=bands();auto rows=windows();
        f<<"],\"steady\":"<<stable<<",\"changed\":"<<moved<<",\"plans\":"<<plans
         <<",\"windows\":"<<rows.rows<<",\"reads\":"<<rows.reads<<",\"hits\":"<<rows.hits<<"}";
        f.close();require(bool(f),"write report");
        std::printf("band plans=%d, query windows=%d, lookups=%llu, reused=%llu\n",plans,rows.rows,rows.reads,rows.hits);
        std::printf("PASS: %d synthetic policy cases, in-flight protection, rollback, legacy replay\n",n);
        return 0;
    }catch(const std::exception& e){std::fprintf(stderr,"%s\n",e.what());return 1;}
}