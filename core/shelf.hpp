#pragma once
#include "residency.hpp"
namespace tide {
// The ordinary CPU cache owns a growing prefix. Until all of it is needed,
// a disjoint suffix may replace ordinary one-shot staging. No byte is
// fetched, pinned or uploaded purely for a loan. A promotion changes only
// pointer ownership; it never copies 1.625 MiB between CPU allocations.
struct Shelf {
    using Ptr=unsigned char*;
    struct Bin { int key=-1;Ptr address=nullptr; };
    std::vector<Bin> slots;
    int hand=0,filled=0,loaned=0;
    U64 hits=0,insertions=0,replaced=0;
    U64 loans=0,recalls=0,promotions=0,loan_hits=0;
    // Policy 1 distributes unused staging across the admission range.
    // Policy 2 prioritizes the start of each resident eviction sweep.
    int lending=0;
    int guard=0,gpu_slots=0;
    int first()const{return int(slots.size())-loaned;}
    void clear(){
        for(auto& bin:slots)bin.key=-1;
        filled=hand=loaned=0;
    }
    void begin(Ledger& table,int selections,int capacity){
        require(selections>=1&&selections<=Slots&&capacity>=0,"invalid staging frontier");
        gpu_slots=capacity;
        guard=selections;
        // This runs only after the route-selection barrier. Keep enough
        // empty cells for every possible regular admission in the layer.
        while(loaned&&first()-filled<guard){
            int i=first();auto& bin=slots[i];
            require(bin.key>=0&&table[bin.key].host==i,"broken loan inverse");
            table[bin.key].host=-1;bin.key=-1;--loaned;++recalls;
        }
    }
    void swap_bins(Ledger& t,int a,int b){
        if(a==b)return;
        std::swap(slots[a],slots[b]);
        if(slots[a].key>=0)t[slots[a].key].host=a;
        if(slots[b].key>=0)t[slots[b].key].host=b;
    }
    bool permitted(int slot,bool saturated)const{
        if(!lending||first()-filled<=guard||slot<0)return false;
        int budget=int(slots.size())-guard-filled;
        if(saturated||gpu_slots<=budget)return true;
        if(lending==2){
            // The deterministic scanner starts with slot zero. Prioritize
            // evenly spaced sweep starts when the loan pool is small.
            int chunks=(gpu_slots+Residency::Sweep-1)/Residency::Sweep;
            if(slot%Residency::Sweep==0)
                return budget>=chunks||((slot/Residency::Sweep)*budget)%chunks<budget;
            if(budget<=chunks)return false;
            int remaining=gpu_slots-chunks,rank=slot-slot/Residency::Sweep-1;
            return (rank*(budget-chunks))%remaining<budget-chunks;
        }
        return (slot*budget)%gpu_slots<budget;
    }
    Ptr landing(Ledger& table,int key,U64 now,bool saturated,Ptr temporary,Policy policy){
        auto& item=table[key];
        bool resident=item.host>=0;
        if(resident){
            require(item.host<int(slots.size())&&slots[item.host].key==key,"missing CPU cache mapping");
            ++hits;
            if(item.host<filled)return slots[item.host].address;
            require(item.host>=first(),"CPU staging hole");
            ++loan_hits;
        }
        bool ordinary=!slots.empty()&&saturated&&(item.weight>=U32(policy==Policy::Legacy?2:2*Credit)||item.slot<0);
        if(!ordinary){
            if(resident)return slots[item.host].address;
            if(!permitted(item.slot,saturated))return temporary;
            int i=first()-1;
            require(i>filled&&slots[i].key<0,"staging loan outside free span");
            slots[i].key=key;item.host=i;++loaned;++loans;
            return slots[i].address;
        }
        if(resident){
            // Exactly the same primary slot a cold ordinary admission
            // would have used. The moved pointers retain their addresses.
            int edge=first();
            require(filled<edge&&slots[filled].key<0,"ordinary admission was displaced");
            swap_bins(table,edge,item.host);
            swap_bins(table,edge,filled);
            --loaned;++promotions;++insertions;++filled;
            return slots[item.host].address;
        }
        int chosen=-1;
        if(filled<(int)slots.size()){
            require(filled<first()&&slots[filled].key<0,"no protected landing space");
            chosen=filled++;
        }else{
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
} // namespace tide
