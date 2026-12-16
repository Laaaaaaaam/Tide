#pragma once
#include "gguf.hpp"
namespace tide {
// Separate logical tensor views from the physical transfer schedule. No DMA
// span may include a gap, embedding row or a routed expert by accident.
struct DensePlan {
    static constexpr U64 Limit=U64(4)<<30,Burst=U64(32)<<20;
    struct Entry {const string* name;const Tensor* tensor;U64 target;};
    struct Range {U64 source,target,bytes;};
    U64 size=0,payload=0;
    std::vector<Entry> entries;
    std::vector<Range> ranges;
    static bool resident(const string& key,bool next){
        if(key.compare(0,7,"blk.40.")==0)return next;
        if(next)return false;
        return key!="token_embd.weight"&&key.find("_exps.weight")==string::npos;
    }
    explicit DensePlan(const GGUF& g,bool next=false){
        for(const auto& it:g.tensors)if(resident(it.first,next))
            entries.push_back({&it.first,&it.second,0});
        require(!entries.empty(),"no dense tensors");
        std::sort(entries.begin(),entries.end(),[](const Entry& a,const Entry& b){
            return a.tensor->offset<b.tensor->offset;
        });
        U64 prior=0;
        for(auto& entry:entries){
            const auto& t=*entry.tensor;
            require(t.offset>=prior&&t.offset<=g.view.size&&t.bytes>0&&t.bytes<=g.view.size-t.offset,"invalid dense extent");
            U64 span=alignup(t.bytes,256);
            require(span<=Limit-size,"dense footprint outside supported range");
            entry.target=size;
            U64 consumed=0;
            while(consumed<t.bytes){
                U64 src=t.offset+consumed,dst=size+consumed;
                if(ranges.empty()||ranges.back().source+ranges.back().bytes!=src||
                   ranges.back().target+ranges.back().bytes!=dst||ranges.back().bytes==Burst)
                    ranges.push_back({src,dst,0});
                auto& range=ranges.back();
                U64 take=std::min(Burst-range.bytes,t.bytes-consumed);
                range.bytes+=take;consumed+=take;
            }
            prior=t.offset+t.bytes;payload+=t.bytes;size+=span;
        }
    }
};
} // namespace tide