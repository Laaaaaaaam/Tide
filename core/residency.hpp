#pragma once
#include <array>
#include <vector>
#include <memory>
#include <cstdint>
#include <algorithm>
namespace tide {
// No weights, tokens, strings or model outputs are stored here. Admission is
// a policy over integer expert IDs. Verification holds a bounded credit journal.
constexpr int Population=LayerCount*E, Slots=K*Width;
enum class Policy:int { Legacy=0, Settled=1, Recent=2 };
constexpr int CountPolicies=3, Credit=16;
struct Demand {
    int slot=-1,host=-1,ticket=-1;
    U32 weight=0;U64 last=0;
    bool touched=false;
};
using Ledger=std::array<Demand,Population>;
inline U32 decay(U32 amount,U64 then,U64 now,Policy kind){
    U64 period=LayerCount*(kind==Policy::Legacy?16:kind==Policy::Settled?8:4);
    U64 elapsed=now-then;
    if(kind==Policy::Recent)elapsed+=then%period;
    return amount>>std::min(U64(15),elapsed/period);
}
inline U32 worth(const Demand& a,U64 now,Policy kind){
    return decay(a.weight,a.last,now,kind);
}
struct Tally {
    U64 requests=0,hits=0,admitted=0,bypassed=0,evicted=0,transferred=0,repeated=0;
    U64 bands=0,split=0,early=0,discarded_votes=0,unconfirmed=0,credits=0;
};
struct Residency {
    static constexpr int Sweep=16;
    struct Ballot {int key;U32 old_weight;U64 old_last;U32 layer,mask;};
    std::array<Ballot,LayerCount*Slots> journal{};
    Ledger items{};
    std::vector<int> resident;
    int capacity=0,fill=0,hand=0,pending=0,width=0;
    U64 clock=0,origin=0;U32 processed=0;
    bool verifying=false;
    Policy policy=Policy::Settled;
    Tally tally;
    void initialize(int count,Policy p){
        require(count>=0&&count<=Population,"resident capacity");
        capacity=count;policy=p;resident.assign(count,-1);
    }
    void trim_to(int count){
        require(count>=0&&count<=capacity&&!width,"trim during residency frame");
        for(int j=count;j<fill;++j)if(resident[j]>=0)items[resident[j]].slot=-1;
        capacity=count;resident.resize(count);fill=std::min(fill,count);hand=0;
    }
    void open_frame(int rows,bool speculate){
        require(!width&&rows>=1&&rows<=Width,"invalid residency frame");
        origin=clock;processed=0;pending=0;width=rows;
        verifying=speculate&&policy!=Policy::Legacy;
    }
    void visit(int layer,const int* keys,int rows){
        require(rows==width&&layer==int(processed)&&layer<LayerCount,"unordered layer");
        clock+=rows;++processed;
        for(int j=0;j<rows*K;++j){
            int key=keys[j],row=j/K;
            require(key>=layer*E&&key<(layer+1)*E,"expert outside layer");
            auto& rec=items[key];
            U32 scale=policy==Policy::Legacy?1u:Credit;
            U32 limit=policy==Policy::Recent?64*Credit:32767*scale;
            if(verifying){
                if(rec.last!=clock){
                    require(pending<int(journal.size()),"credit journal full");
                    rec.ticket=pending++;
                    journal[rec.ticket]={key,rec.weight,rec.last,processed,0};
                }
                auto& vote=journal[rec.ticket];
                require(vote.key==key&&!(vote.mask&(1u<<row)),"duplicate expert vote");
                vote.mask|=1u<<row;
                // Credit provisionally at full value: even speculative rows must run.
            }
            rec.weight=std::min(limit,decay(rec.weight,rec.last,clock,policy)+scale);
            rec.last=clock;
        }
    }
    int allocate(int key,int ephemeral,int* victim=nullptr){
        if(victim)*victim=-1;
        auto& item=items[key];
        if(item.slot>=0){++tally.hits;return item.slot;}
        int slot=-1;
        if(fill<capacity)slot=fill++;
        else if(capacity){
            U32 weakest=UINT32_MAX;
            for(int trial=0;trial<Sweep;++trial){
                int j=hand++;if(hand==capacity)hand=0;
                int other=resident[j];
                if(items[other].last==clock)continue;
                U32 prior=worth(items[other],clock,policy);
                if(prior<weakest){weakest=prior;slot=j;}
            }
            if(slot>=0&&weakest>item.weight)slot=-1;
        }
        if(slot<0){++tally.bypassed;return capacity+ephemeral;}
        if(resident[slot]>=0){
            if(victim)*victim=resident[slot];
            items[resident[slot]].slot=-1;++tally.evicted;
        }
        ++tally.admitted;resident[slot]=key;item.slot=slot;
        return slot;
    }
    void settle(int keep){
        require(width&&keep>=0&&keep<=width,"invalid accepted prefix");
        if(verifying){
            U32 trusted=(1u<<keep)-1;
            U32 limit=policy==Policy::Recent?64*Credit:32767*Credit;
            for(int i=0;i<pending;++i){
                const auto& vote=journal[i];auto& rec=items[vote.key];
                U32 solid=0,discarded=0;
                for(int j=0;j<width;++j)if((vote.mask>>j)&1u){
                    if((trusted>>j)&1u)++solid;else ++discarded;
                }
                tally.credits+=solid;tally.discarded_votes+=discarded;
                if(!solid){
                    // Physical placement is not "rolled back": weight bytes are
                    // immutable. A rejected-only visitor earns no durable credit.
                    rec.weight=vote.old_weight;rec.last=vote.old_last;
                    ++tally.unconfirmed;
                }else{
                    rec.last=origin+vote.layer*keep;
                    rec.weight=std::min(limit,decay(vote.old_weight,vote.old_last,rec.last,policy)+Credit*solid);
                }
                rec.ticket=-1;
            }
            clock=origin+processed*keep;
        }
        pending=width=0;verifying=false;
    }
    U64 loads()const{return tally.admitted+tally.bypassed;}
    void invalidate(){
        std::fill(resident.begin(),resident.end(),-1);
        for(auto& x:items)x=Demand{};
        fill=hand=pending=width=0;clock=origin=processed=0;verifying=false;
    }
};
// Optional online counterfactual. Feed exactly the same ordered groups into
// parallel ledgers; only the chosen one owns weight storage. Never retain a
// route trace or run extra model evaluations to compare residency policies.
struct Choice : Residency {
    using Counts=std::array<U64,CountPolicies>;
    std::array<std::unique_ptr<Residency>,CountPolicies> rivals{};
    bool auditing=false,selecting=false,pilot_completed=false;
    U64 sampled=0;
    Counts start{},mid{},observed{};
    void select(Policy p,bool audit,bool pilot=false){
        require(!width&&!fill&&!loads(),"choose cache policy before inference");
        std::array<std::unique_ptr<Residency>,CountPolicies> fresh{};
        if(audit||pilot)for(int i=0;i<CountPolicies;++i)if(pilot||i!=int(p)){
            fresh[i]=std::make_unique<Residency>();fresh[i]->initialize(capacity,Policy(i));
        }
        require(!pilot||p==Policy::Legacy,"pilot starts in legacy policy");
        rivals.swap(fresh);auditing=audit;selecting=pilot;policy=p;
        pilot_completed=false;sampled=0;
    }
    void open_frame(int n,bool probing){
        Residency::open_frame(n,probing);
        if(auditing||selecting)for(auto& r:rivals)if(r)r->open_frame(n,probing);
    }
    void visit(int layer,const int* keys,int rows){
        Residency::visit(layer,keys,rows);
        if(auditing||selecting)for(auto& r:rivals)if(r)r->visit(layer,keys,rows);
    }
    int allocate(int key,int ephemeral,int* victim=nullptr){
        if(auditing||selecting)for(auto& r:rivals)if(r)(void)r->allocate(key,ephemeral);
        return Residency::allocate(key,ephemeral,victim);
    }
    void elect(int n){
        U64 previous=sampled;sampled+=n;
        if(previous<32&&sampled>=32)for(int i=0;i<CountPolicies;++i)start[i]=rivals[i]->loads();
        if(previous<96&&sampled>=96)for(int i=0;i<CountPolicies;++i)mid[i]=rivals[i]->loads()-start[i];
        if(sampled<160)return;
        int selected=0;
        for(int i=0;i<CountPolicies;++i){
            observed[i]=rivals[i]->loads()-start[i];
            if(mid[i]<=mid[0]&&observed[i]-mid[i]<=observed[0]-mid[0]&&observed[i]<observed[selected])selected=i;
        }
        // A one-off warmup, then two independent windows. A change needs a
        // stable win beyond 2% and a migration margin; never alter an output.
        U64 margin=std::max(U64(32),observed[0]/50+U64(capacity)/64);
        if(selected&&observed[selected]+margin<observed[0]){
            const auto& winner=*rivals[selected];
            // Only copy demand history. Copying the hypothetical pointer map
            // would tag arbitrary, unrelated weight bytes as cache hits.
            for(int i=0;i<Population;++i){
                items[i].last=winner.items[i].last;
                items[i].weight=winner.items[i].weight;
            }
            policy=winner.policy;clock=winner.clock;
        }
        selecting=false;pilot_completed=true;
        if(!auditing)for(auto& r:rivals)r.reset();
    }
    void settle(int n){
        Residency::settle(n);
        if(auditing||selecting)for(auto& r:rivals)if(r)r->settle(n);
        if(selecting)elect(n);
    }
    void trim_to(int count){
        Residency::trim_to(count);
        if(auditing||selecting)for(auto& r:rivals)if(r)r->trim_to(count);
    }
    U64 count(Policy p)const{
        if(!auditing)return 0;
        const auto& shadow=rivals[int(p)];
        return shadow?shadow->loads():loads();
    }
    void invalidate(){
        Residency::invalidate();
        if(auditing||selecting)for(auto& r:rivals)if(r)r->invalidate();
        if(selecting){sampled=0;start={};mid={};}
    }
};
} // namespace tide
