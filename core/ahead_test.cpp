// No GPU/weights, emulated queue completions in adversarial order.
// The ledger and admission code are exactly the production implementations.
#include "gguf.hpp"
#include <cstdio>
#include <random>
namespace tide {
constexpr int LayerCount=40,E=256,K=8,Width=8,AttentionBudget=2048;
}
#include "resident.hpp"
using namespace tide;
struct Digest {
    U64 cases=0,layers=0,ids=0,victims=0,uploads=0,shrinks=0,resets=0,rewinds=0;
    U64 stale_masked=0,checks=0,all_hits=0,sweeps=0;
    AheadCounts stats;
};
using Mirror=std::array<Site,Population>;
static int consult(const Mirror& slots,int key,int active){
    return visible_site(slots[key],active)-1;
}
static void check_all(Digest& sum,const Residency& ledger,const Mirror& slots){
    for(int key=0;key<Population;++key){
        int site=consult(slots,key,ledger.capacity);
        require(site==ledger.items[key].slot,"stale mirror");
        if(site>=0)require(site<ledger.fill&&ledger.resident[site]==key,"bad owner");
        if(slots[key]>ledger.capacity)++sum.stale_masked;
    }
    ++sum.sweeps;
}
void exercise(int cap,Policy policy,int shape,Digest& sum){
    auto primary=std::make_unique<Choice>();auto reference=std::make_unique<Residency>();
    primary->initialize(cap,policy);reference->initialize(cap,policy);
    auto& cache=*primary;
    auto slots=std::make_unique<Mirror>();
    auto& map=*slots;
    AheadGate gate;
    std::mt19937 random(1701+32*cap+8*int(policy)+shape);
    std::vector<unsigned char> storage(cap+Slots);
    for(int t=0;t<48;++t){
        if(t==19||t==39){
            int n=(t==19?cap*2/3:cap/3);
            cache.trim_to(n);reference->trim_to(n);++sum.shrinks;
            check_all(sum,cache,map);
        }
        if(t==31){
            cache.invalidate();reference->invalidate();map.fill(0);gate=AheadGate{};++sum.resets;
            check_all(sum,cache,map);
        }
        bool verify=t%9==3;
        int rows=verify?4:(t%13==0?8:t%11==2?2:1);
        bool dual=t%10!=7;
        cache.open_frame(rows,verify);reference->open_frame(rows,verify);
        for(int l=0;l<LayerCount;++l){
            std::array<int,Slots> keys{},before{},rank{},seen{};
            std::array<Band,Slots> plan{};
            bool issue=gate.issue(l,rows,cache.capacity,dual);
            require(!issue||(rows==1&&dual&&cache.capacity>0),"invalid advance");
            int count=0;
            for(int r=0;r<rows;++r){
                std::array<bool,E> used{};
                int stable=shape==0?8:shape==1?5:(t%6==1?8:0);
                int seed=(shape==2&&t%6==2)?64:0;
                for(int k=0;k<K;++k){
                    int id=k<stable?seed+(k+t)%stable:(int(random()%248)+8);
                    while(used[id])id=(id+1)%E;
                    used[id]=true;
                    int j=r*K+k,key=l*E+id;keys[j]=key;
                    before[j]=consult(map,key,cache.capacity);
                    int wire=wire_id(id,map[key],cache.capacity);
                    require(canonical_expert(wire,l,cache.items)==id&&
                            before[j]==cache.items[key].slot,"wrong early lookup");
                    if(issue&&before[j]>=0)seen[j]=1;
                    ++sum.ids;
                }
            }
            cache.visit(l,keys.data(),rows);reference->visit(l,keys.data(),rows);
            int issued=0,granted=0;
            auto resolve=[&](int j,int)->Destination{
                int key=keys[j],old=-1;
                bool hit=cache.items[key].slot>=0;
                require(hit==(before[j]>=0),"hit changed during allocation");
                int slot=cache.allocate(key,j,&old);
                require(slot==reference->allocate(key,j),"recording changed placement");
                if(hit)require(slot==before[j]&&old==-1,"early owner evicted");
                if(!hit)++sum.uploads;
                if(old>=0)++sum.victims;
                Change delta=admission(key,old,slot,cache.capacity,hit);
                if(delta.key>=0)++granted;
                if(issue&&hit)++issued;
                return {storage.data()+slot,hit,delta};
            };
            Counts n=plan_groups(plan.data(),keys.data(),rows,resolve);
            count=n.total;
            require(issued==(issue?n.ready:0),"early tally");
            if(n.ready==count&&rows==1)++sum.all_hits;
            int edited=0;
            for(int i=0;i<count;++i){
                rank[i]=i;
                const Band& group=plan[i];
                for(int h=0;h<group.used;++h){
                    int j=group.slot[h];int key=keys[j];
                    if(!issue||i>=n.ready)++seen[j];
                    int slot=cache.items[key].slot;
                    if(slot<0)slot=cache.capacity+group.slot[0];
                    require(group.data==storage.data()+slot,"misdirected launch");
                }
                const Change& change=group.change;
                if(change.key<0)continue;
                ++edited;
                require(i>=n.ready&&consult(map,change.key,cache.capacity)<0,"duplicate install");
                if(change.victim>=0)
                    require(consult(map,change.victim,cache.capacity)==change.slot,"bad eviction");
                for(int p=0;p<i;++p){
                    const Change& prior=plan[p].change;
                    if(prior.key<0)continue;
                    require(change.slot!=prior.slot&&prior.key!=change.key&&prior.victim!=change.key&&
                            change.victim!=prior.key&&(change.victim<0||prior.victim!=change.victim),
                            "two concurrent updates share a key or slot");
                }
            }
            require(edited==granted,"lost directory edit");
            for(int j=0;j<rows*K;++j)require(seen[j]==1,"launch skipped or duplicated");
            std::shuffle(rank.begin(),rank.begin()+count,random);
            for(int i=0;i<count;++i)publish_change(map.data(),plan[rank[i]].change);
            for(int j=0;j<rows*K;++j){
                require(consult(map,keys[j],cache.capacity)==cache.items[keys[j]].slot,"bad postcondition");
                ++sum.checks;
            }
            gate.see(l,n.ready,granted,count);
            sum.stats.record(rows,count,n.ready,granted,issue,true);
            ++sum.layers;
        }
        int committed=verify?(1+int(random()%4)):rows;
        if(committed<rows)++sum.rewinds;
        cache.settle(committed);reference->settle(committed);
        require(cache.resident==reference->resident&&cache.tally.transferred==reference->tally.transferred&&
                cache.tally.hits==reference->tally.hits&&cache.loads()==reference->loads(),"decision drift");
        check_all(sum,cache,map);
    }
    ++sum.cases;
}
int main(){
    try{
        Digest s;
        for(int cap:{0,7,64,320,1024,2520})for(int p=0;p<3;++p)
            for(int shape=0;shape<3;++shape)exercise(cap,Policy(p),shape,s);
        const auto& a=s.stats;
        require(a.issued==a.complete+a.mixed+a.empty&&a.issued<=a.scalar&&
                a.omitted==a.hot*sizeof(Band)&&a.omitted&&a.mixed&&a.empty&&a.complete&&
                s.stale_masked&&s.victims&&s.checks==s.ids,"incomplete coverage");
        auto ledger=std::make_unique<Ledger>();
        bool caught=false;
        try{(void)canonical_expert(257,0,*ledger);}catch(const std::runtime_error&){caught=true;}
        require(caught,"invalid slot accepted");
        std::printf("%llu %llu %llu %llu %llu %llu %llu %llu %llu %llu %llu %llu ",
            s.cases,s.layers,s.ids,s.victims,s.uploads,s.shrinks,s.resets,s.rewinds,s.stale_masked,s.checks,s.all_hits,s.sweeps);
        std::printf("%llu %llu %llu %llu %llu %llu %llu %llu %llu\n",
            a.scalar,a.issued,a.hot,a.complete,a.mixed,a.empty,a.descriptors,a.omitted,a.edits);
        return 0;
    }catch(const std::exception& e){std::fprintf(stderr,"%s\n",e.what());return 1;}
}
