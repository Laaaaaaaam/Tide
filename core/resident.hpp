#pragma once
#include "dispatch.hpp"
#include "residency.hpp"
namespace tide {
static_assert(Population<65535&&E==256,"site encoding");
// One readiness bit per layer. A miss is never approximated: the flag only
// decides whether to pay for a launch before the CPU rendezvous. A cold
// first visit can arm a layer it just populated, not a bypass-only layer.
struct AheadGate {
    std::array<unsigned char,LayerCount> history{};
    void see(int layer,int ready,int granted,int count){
        require(layer>=0&&layer<LayerCount&&ready>=0&&granted>=0&&
                ready+granted<=count&&count>=K&&count<=Slots,"bad hot dispatch census");
        int useful=ready+(history[layer]==0?granted:0);
        history[layer]=2*useful>=count?2:1;
    }
    bool issue(int layer,int rows,int active,bool dual)const{
        return dual&&rows==1&&active>0&&layer>=0&&layer<LayerCount&&history[layer]==2;
    }
};
struct AheadCounts {
    U64 scalar=0,issued=0,hot=0,complete=0,mixed=0,empty=0;
    U64 descriptors=0,omitted=0,edits=0,setup=0;
    void record(int rows,int count,int ready,int granted,bool ahead,bool tracked){
        if(rows==1)++scalar;
        descriptors+=sizeof(Band)*(count-(ahead?ready:0));
        if(tracked)edits+=granted;
        if(!ahead)return;
        require(rows==1&&count==K&&ready>=0&&ready<=K&&tracked,"unbalanced advance issue");
        ++issued;hot+=ready;omitted+=sizeof(Band)*ready;
        if(ready==count)++complete;
        else if(ready)++mixed;
        else ++empty;
    }
};
// Allocation order, victim identity and ownership stay entirely on the CPU.
// Each newly resident item carries exactly one directory edit in its existing
// DMA descriptor. No ticket is emitted for a hit or a one-use bypass.
inline Change admission(int key,int victim,int slot,int capacity,bool present){
    if(present||slot>=capacity)return Change{};
    require(key>=0&&key<Population&&victim>=-1&&victim<Population&&victim!=key&&slot>=0,
            "bad residency edit");
    return Change{key,victim,slot};
}
inline int canonical_expert(int wire,int layer,const Ledger& ledger){
    require(wire>=0&&layer>=0&&layer<LayerCount,"bad early route");
    int id=wire&255;
    require((wire>>8)==ledger[layer*E+id].slot+1,"GPU and host residency maps diverged");
    return id;
}
} // namespace tide
