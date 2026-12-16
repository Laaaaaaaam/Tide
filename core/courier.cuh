#pragma once
#include "mix.cuh"
#include "residency.hpp"
#include "shelf.hpp"
#include "shipping.hpp"
#include <chrono>
namespace tide {
using TimePoint=std::chrono::steady_clock;
inline U64 nanos(TimePoint::time_point t){
    return static_cast<U64>(std::chrono::duration_cast<std::chrono::nanoseconds>(TimePoint::now()-t).count());
}
struct Parcel {
    int id;
    Byte* host;
    Byte* device;
    bool virgin;
    void load(const Experts& e)const{
        std::memcpy(host,e.gate+id*GUStride,GUStride);
        std::memcpy(host+GUStride,e.up+id*GUStride,GUStride);
        std::memcpy(host+2*GUStride,e.down+id*DownStride,DownStride);
    }
    void send(Stream q)const{upload(device,host,ExpertBytes,q);}
};
using Partner=Sorter<Experts,Parcel>;
struct WorkingSet {
    U64 ram=0,commit=0;
    static WorkingSet room(){
#ifdef _WIN32
        MEMORYSTATUSEX s{};s.dwLength=sizeof(s);
        if(GlobalMemoryStatusEx(&s))return {s.ullAvailPhys>>20,s.ullAvailPageFile>>20};
#endif
        return {};
    }
    int budget(int requested)const{
        if(ram<9216||commit<8192)return 0;
        U64 cap=std::min({ram-8192,commit-7168,U64(2048)});
        if(requested<0)return int(std::min(cap,ram>=17408?U64(1024):U64(512)));
        return int(std::min(cap,U64(requested)));
    }
};
struct Courier : Shelf {
    // A host slot is the actual DMA source, not another copy after staging.
    // Victims still live on the GPU are preferred over sole host copies.
    static constexpr int Group=32;
    std::vector<Host<Byte>> slabs;
    std::unique_ptr<Partner> partner;
    bool hints=false;
    U64 fetched=0,parallel=0,hinted=0,wall_ns=0,shrinks=0,early_jobs=0;
    explicit Courier(int request,int lanes,bool prefetch):hints(prefetch){
        require(request>=-1&&request<=2048&&(lanes==1||lanes==2),"cache configuration");
        if(lanes==2)partner=std::make_unique<Partner>();
        int mb=WorkingSet::room().budget(request);
        int chunks=int((U64(mb)<<20)/(Group*ExpertBytes));
        slots.reserve(chunks*Group);slabs.reserve(chunks);
        for(int j=0;j<chunks;++j){
            try { slabs.emplace_back(size_t(Group)*ExpertBytes); }
            catch(const std::runtime_error&){(void)TIDE_RT(GetLastError)();break;}
            for(int i=0;i<Group;++i)slots.push_back(Bin{-1,slabs.back().p+size_t(i)*ExpertBytes});
        }
    }
    void pressure(Ledger& table){
        if(slabs.empty())return;
        auto s=WorkingSet::room();
        if(s.ram>=6400&&s.commit>=5500)return;
        for(auto& slot:slots)if(slot.key>=0)table[slot.key].host=-1;
        Shelf::clear();slots.clear();slabs.clear();++shrinks;
    }
    void advise(const Experts& e,const Parcel* jobs,int count){
#ifdef _WIN32
        if(!hints||count<3)return;
        std::array<WIN32_MEMORY_RANGE_ENTRY,Slots*3> spans{};
        int n=0;
        for(int lane=0;lane<3;++lane){
            Bytes src=lane==0?e.gate:lane==1?e.up:e.down;
            size_t width=lane==2?DownStride:GUStride;
            for(int i=0;i<count;++i)if(jobs[i].virgin){
                auto& s=spans[n++];s.VirtualAddress=const_cast<Byte*>(src+size_t(jobs[i].id)*width);
                s.NumberOfBytes=width;
            }
        }
        if(n>=9&&PrefetchVirtualMemory(GetCurrentProcess(),n,spans.data(),0))hinted+=n/3;
#endif
    }
    template<class Emit> void deliver(const Experts& e,Parcel* jobs,int count,bool dynamic,Emit emit){
        if(!count)return;
        auto start=TimePoint::now();
        if(hints){
            std::sort(jobs,jobs+count,[](const Parcel& a,const Parcel& b){return a.id<b.id;});
            advise(e,jobs,count);
        }
        if(partner&&count>=4){
            auto completed=partner->supply(e,jobs,count,dynamic,emit);
            parallel+=completed.worker;early_jobs+=completed.early;
        }else for(int j=0;j<count;++j){jobs[j].load(e);emit(jobs[j]);}
        fetched+=count;wall_ns+=nanos(start);
    }
};
} // namespace tide