#pragma once
#include <array>
namespace tide {
// Shared by the exact CPU oracle tests and the live GPU dispatch path. All
// dimensions are compile-time bounds supplied by mix.cuh or the test fixture.
static_assert(AttentionBudget==2048 && K==8 && (Width==4||Width==8),"encoded group layout");
#if defined(__CUDACC__) || defined(__HIPCC__)
#define TIDE_BOTH __host__ __device__ __forceinline__
#else
#define TIDE_BOTH inline
#endif
// Install and revoke are a single commit. Negative keys mean no change.
// A slot index in the arithmetic tile never exceeds 63, including wide
// prefill. Reuse those bytes rather than transferring another update list.
using Site=std::uint16_t;
struct Change {int key=-1,victim=-1,slot=-1;};
static_assert(E==256,"wire id width");
TIDE_BOTH U64 window_label(U64 generation,int rank){
    return (generation<<9)|U64(rank);
}
TIDE_BOTH int prior_row(int token,int previous,const U64* index,U64 generation){
    if(token>=previous)return -1;
    if(previous<=AttentionBudget)return token;
    if(token>=previous-(previous&3))return AttentionBudget+(token&3);
    U64 code=index[token/4];
    return (code>>9)==generation?4*int(code&511)+(token&3):-1;
}
// Zero denotes absence, so a trimmed suffix can never alias slot zero.
TIDE_BOTH int visible_site(Site encoded,int active){
    return int(encoded)<=active?int(encoded):0;
}
TIDE_BOTH int wire_id(int id,Site location,int active){
    return id|(visible_site(location,active)<<8);
}
TIDE_BOTH void publish_change(Site* directory,const Change& edit){
    if(edit.key<0)return;
    if(edit.victim>=0)directory[edit.victim]=0;
    directory[edit.key]=static_cast<Site>(edit.slot+1);
}
#undef TIDE_BOTH
// One descriptor per unique requested expert, with a stable destination per
// top-K slot. The owner pointers are provided by the caller, never serialized.
struct Band {
    Bytes data=nullptr;
    int used=0;
    unsigned char slot[Width]{};
    Change change{};
};
static_assert(sizeof(Band)==32&&Width*K<=256,"bounded lane descriptor");
struct Counts {int total=0,ready=0;};
struct Destination {Bytes address;bool present;Change change{};};
template<class Resolve>
inline Counts plan_groups(Band* plan,const int* keys,int rows,Resolve resolve){
    require(plan&&keys&&rows>=1&&rows<=Width,"invalid descriptor arguments");
    std::array<int,E> seen{};
    int waiting=K*Width,ready=0;
    for(int j=0;j<rows*K;++j){
        int id=keys[j]%E;
        require(keys[j]>=0 && keys[j]/E==keys[0]/E,"mixed expert layers");
        if(seen[id]){
            auto& group=plan[seen[id]-1];
            require(group.used<rows&&group.slot[group.used-1]/K!=j/K,"duplicate expert within token");
            group.slot[group.used++]=static_cast<unsigned char>(j);
        }else{
            Destination d=resolve(j,id);
            int index=d.present?ready++:--waiting;
            require(d.address&&ready<=waiting,"dispatch table overflow");
            seen[id]=index+1;plan[index]=Band{d.address,1,{static_cast<unsigned char>(j)},d.change};
        }
    }
    int late=K*Width-waiting;
    if(waiting!=ready)for(int j=0;j<late;++j)plan[ready+j]=plan[waiting+j];
    return Counts{ready+late,ready};
}
} // namespace tide