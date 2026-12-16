// Sunday Tide 0.1.7 / Harbor. MIT. A bounded decode-only, read-through cache
// underneath the upstream VRAM + resident RAM tiers. No guesses are returned.
// Each instance belongs to exactly one open immutable expert source.
#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <psapi.h>
#endif
namespace strata::tide {
class Harbor final {
public:
    using u64=std::uint64_t;
    using byte=std::uint8_t;
    using Clock=std::chrono::steady_clock;
    static constexpr u64 MiB=1ull<<20;
    static constexpr u64 max_cap=8192*MiB;
    static constexpr std::size_t max_keys=262144;
    static constexpr std::size_t batch_limit=64;
    // "Working" is headroom to a process-local *hard* maximum; no hard cap => unlimited.
    struct Room { u64 physical=0, commit=0, working=~u64(0); };
    using Probe=bool(*)(void*,Room&);
    struct Stats {
        u64 demands=0, hits=0, requested=0, avoided=0, inserts=0, evictions=0;
        u64 resident=0, peak=0, pressure_frees=0, idle_frees=0, pressure_ticks=0, failed_alloc=0;
        u64 probation=0, protected_skips=0, bad_shape=0, errors=0, polls=0;
        u64 file_batches=0, saved_batches=0, overlapped_batches=0, overlapped_bytes=0;
    };
    // Return an empty handle on unsupported systems, opt-out or allocation failure.
    static std::shared_ptr<Harbor> open(std::int64_t layers,std::int64_t width) noexcept {
#if defined(_WIN32)
        char raw[16]={};std::size_t used=0;
#if defined(_MSC_VER)
        if(getenv_s(&used,raw,sizeof raw,"TIDE_HARBOR_MIB")!=0||used<=1)return {};
#else
        const char* p=std::getenv("TIDE_HARBOR_MIB");
        if(!p||!*p||std::strlen(p)>=sizeof raw)return {};
        std::memcpy(raw,p,std::strlen(p)+1);(void)used;
#endif
        const char* s=raw;
        if(!valid_dimensions(layers,width))return {};
        unsigned long long val=0;
        for(;*s;s++){
            if(*s<'0'||*s>'9')return {};
            val=10*val+unsigned(*s-'0');
            if(val>8192)return {};
        }
        if(!val)return {};
        try {
            auto c=std::make_shared<Harbor>(layers,width,val*MiB,&windows,nullptr,true,90000,true);
            std::fprintf(stderr,"Sunday Tide: Harbor decode-only tier armed; cap=%llu MiB, RAM floor=7168 MiB, commit floor=4608 MiB, idle release=90s\n",val);
            return c;
        } catch(...) {
            std::fprintf(stderr,"Sunday Tide: Harbor unavailable; continuing with the source's own file tier\n");
        }
#else
        (void)layers;(void)width;
#endif
        return {};
    }
    static bool valid_dimensions(std::int64_t layers,std::int64_t width) noexcept {
        return layers>0 && width>0 && u64(layers)<=max_keys/u64(width);
    }
    Harbor(std::int64_t layers,std::int64_t width,u64 cap,Probe probe,void* ctx,
           bool background=true,u64 idle_ms=90000,bool log=false)
        :layers_(layers),width_(width),cap_(std::min(cap,max_cap)),probe_(probe),ctx_(ctx),
         clocked_(background),idle_ms_(idle_ms),log_(log) {
        if(!valid_dimensions(layers,width)||!probe_) { cap_=0;return; }
        const auto n=std::size_t(layers)*std::size_t(width);
        entries_.resize(n);active_.reserve(n);
        if(!cap_)return;
        refresh();
        if(clocked_)worker_=std::thread([this](){janitor();});
    }
    ~Harbor(){
        if(worker_.joinable()){
            { std::lock_guard<std::mutex> l(mu_);done_=true; }
            signal_.notify_all();worker_.join();
        }
        if(log_)report("close");
    }
    Harbor(const Harbor&)=delete;
    Harbor& operator=(const Harbor&)=delete;
    Stats stats() const {std::lock_guard<std::mutex> l(mu_);return stats_; }
    u64 limit() const {std::lock_guard<std::mutex> l(mu_);return target_; }
    void refresh(){
        std::lock_guard<std::mutex> l(mu_);
        policy_locked(Clock::now());
    }
    void checkpoint() const {if(log_)report("sample");}
    // 'reader' remains the trusted implementation. All misses are submitted as
    // one batch in order; a failure publishes none. The original buffers remain
    // caller-owned. There are no pointers into the tier after the copy returns.
    template<class Fill,class Geometry,class Reader>
    bool read(bool decode,const Fill* work,std::size_t n,const Geometry& lengths,Reader&& reader){
        return read_pipelined(decode,work,n,lengths,[&](const Fill* f,std::size_t count,
                                    void(*)(void*),void*){return reader(f,count);});
    }
    // For an overlapped reader: it may run the callback exactly once after
    // submitting the disk requests and before waiting. No callback is retained
    // after the call; the fallback also works if no I/O was submitted.
    template<class Fill,class Geometry,class Reader>
    bool read_pipelined(bool decode,const Fill* work,std::size_t n,const Geometry& lengths,Reader&& reader){
        if(!decode||!cap_||!work||!n||n>batch_limit)return reader(work,n,nullptr,nullptr);
        Pending copies(*this);
        std::array<Fill,batch_limit> misses;
        std::array<std::size_t,batch_limit> keys;
        std::array<std::size_t,batch_limit> sizes;
        for(std::size_t j=0;j<n;j++){
            const auto& f=work[j];
            if(f.layer<0||f.layer>=layers_||f.e<0||f.e>=width_||!f.dst||
               std::size_t(f.layer)>=lengths.size()||!lengths[std::size_t(f.layer)]||
               u64(lengths[std::size_t(f.layer)])>std::numeric_limits<std::size_t>::max()){
                std::lock_guard<std::mutex> l(mu_);++stats_.bad_shape;return false;
            }
        }
        std::size_t count=0;
        for(std::size_t j=0;j<n;j++){
            const auto& f=work[j];
            const std::size_t key=std::size_t(f.layer)*std::size_t(width_)+std::size_t(f.e);
            const std::size_t bytes=std::size_t(lengths[std::size_t(f.layer)]);
            if(!find(key,bytes,f.dst,copies)){
                keys[count]=key;sizes[count]=bytes;misses[count++]=f;
            }
        }
        {
            std::lock_guard<std::mutex> l(mu_);
            if(count)++stats_.file_batches;else ++stats_.saved_batches;
        }
        if(!count){copies.drain(false);return true;}
        const bool ok=reader(misses.data(),count,copies.count?&Pending::callback:nullptr,&copies);
        copies.drain(false);
        if(!ok){
            std::lock_guard<std::mutex> l(mu_);++stats_.errors;return false;
        }
        for(std::size_t i=0;i<count;i++)offer(keys[i],sizes[i],misses[i].dst);
        return true;
    }
private:
    struct Free {
        void operator()(byte* ptr) const noexcept {
#if defined(_WIN32)
            if(ptr)(void)VirtualFree(ptr,0,MEM_RELEASE);
#else
            std::free(ptr);
#endif
        }
    };
    using Block=std::unique_ptr<byte,Free>;
    static Block create(std::size_t bytes) noexcept {
#if defined(_WIN32)
        return Block(static_cast<byte*>(VirtualAlloc(nullptr,bytes,MEM_RESERVE|MEM_COMMIT,PAGE_READWRITE)));
#else
        return Block(static_cast<byte*>(std::malloc(bytes)));
#endif
    }
#if defined(_WIN32)
    static bool windows(void*,Room& r) noexcept {
        MEMORYSTATUSEX m{};m.dwLength=sizeof m;
        if(!GlobalMemoryStatusEx(&m))return false;
        r.physical=m.ullAvailPhys;r.commit=m.ullAvailPageFile;
        SIZE_T minimum=0,maximum=0;DWORD flags=0;
        if(!GetProcessWorkingSetSizeEx(GetCurrentProcess(),&minimum,&maximum,&flags))return false;
        if(flags&QUOTA_LIMITS_HARDWS_MAX_ENABLE){
            PROCESS_MEMORY_COUNTERS counters{};counters.cb=sizeof counters;
            if(!GetProcessMemoryInfo(GetCurrentProcess(),&counters,sizeof counters))return false;
            r.working=sub(maximum,counters.WorkingSetSize);
        }
        return true;
    }
#endif
    struct Slot {
        Block block;
        std::size_t size=0,index=0;
        u64 charge=0,last=0;
        std::uint32_t readers=0;
        std::uint8_t fast=0,slow=0;
        bool filling=false;
    };
    // Leases are held only until the in-thread copy completes. No other
    // thread may replace or evict a slot while its reader count is nonzero.
    struct Pending {
        struct Item { Slot* slot;byte* dst; };
        Harbor& owner;
        std::array<Item,batch_limit> list;
        std::size_t count=0;
        explicit Pending(Harbor& c):owner(c){}
        Pending(const Pending&)=delete;
        Pending& operator=(const Pending&)=delete;
        ~Pending(){drain(false);}
        static void callback(void* ptr){static_cast<Pending*>(ptr)->drain(true);}
        void drain(bool issued){
            if(!count)return;
            u64 bytes=0;
            for(std::size_t i=0;i<count;i++){
                const auto& job=list[i];auto& s=*job.slot;
                std::memcpy(job.dst,s.block.get(),s.size);bytes+=s.size;
            }
            std::lock_guard<std::mutex> l(owner.mu_);
            for(std::size_t i=0;i<count;i++)--list[i].slot->readers;
            count=0;
            if(issued){++owner.stats_.overlapped_batches;owner.stats_.overlapped_bytes+=bytes;}
            if(owner.stats_.resident>owner.target_)owner.prune_locked(false);
        }
    };
    static u64 sub(u64 a,u64 b) {return a>b?a-b:0;}
    static u64 charge_of(std::size_t bytes) {
        // Rounded up, never undercounting committed allocation pages on Windows.
        return bytes>max_cap?max_cap+1:(u64(bytes)+65535)&~u64(65535);
    }
    static unsigned fade(unsigned value,u64 bits) {return bits>=8?0:value>>unsigned(bits);}
    unsigned now_score(const Slot& s) const {
        const unsigned burst=fade(s.fast,(tick_>>11)-(s.last>>11));
        const unsigned history=fade(s.slow,(tick_>>14)-(s.last>>14));
        return 5*burst+history;
    }
    void touch(Slot& s){
        ++tick_;
        s.fast=std::uint8_t(std::min<unsigned>(15,1+fade(s.fast,(tick_>>11)-(s.last>>11))));
        s.slow=std::uint8_t(std::min<unsigned>(63,1+fade(s.slow,(tick_>>14)-(s.last>>14))));
        s.last=tick_;
    }
    void drop(Slot& s,Block* recycle=nullptr){
        if(!s.block||s.readers||s.filling)return;
        const auto tail=active_.back();
        active_[s.index]=tail;entries_[tail].index=s.index;active_.pop_back();
        if(recycle)*recycle=std::move(s.block);
        else s.block.reset();
        stats_.resident-=s.charge;s.size=0;s.charge=0;++stats_.evictions;
    }
    // Bounded two-timescale CLOCK. A first-touch sweep gets no slot. The
    // rotating sample is independent of the numeric layer or expert order.
    Slot* victim(const Slot* proposal,bool pressure){
        if(active_.empty())return nullptr;
        Slot* best=nullptr;
        const auto n=pressure?active_.size():std::min<std::size_t>(32,active_.size());
        for(std::size_t i=0;i<n;i++){
            hand_=(hand_+1)%active_.size();
            auto& s=entries_[active_[hand_]];
            if(s.readers||s.filling)continue;
            if(pressure)return &s;
            if(!best||now_score(s)<now_score(*best)||
               (now_score(s)==now_score(*best)&&s.last<best->last))best=&s;
        }
        if(!best||!proposal)return best;
        // A recent resident wins ties, avoiding turnover at the boundary.
        if(now_score(*proposal)<=now_score(*best)&&tick_-best->last<4096)return nullptr;
        return best;
    }
    void prune_locked(bool idle){
        while(stats_.resident>target_){
            auto* v=victim(nullptr,true);
            if(!v)break;
            if(idle)stats_.idle_frees+=v->charge;
            else stats_.pressure_frees+=v->charge;
            drop(*v);
        }
    }
    void policy_locked(Clock::time_point now){
        ++stats_.polls;
        Room room{};
        const bool ok=probe_(ctx_,room);
        const bool idle=idle_ms_&&std::chrono::duration_cast<std::chrono::milliseconds>(now-last_).count()>=
            static_cast<std::int64_t>(idle_ms_);
        const u64 physical=7168*MiB,commit=4608*MiB,working=768*MiB;
        if(!ok||idle){
            target_=0;
            if(!ok)++stats_.pressure_ticks;
            if(idle)idled_=true;
        } else {
            const u64 need=std::max({sub(physical,room.physical),sub(commit,room.commit),sub(working,room.working)});
            const u64 spare=std::min({sub(room.physical,physical),sub(room.commit,commit),sub(room.working,working)});
            const u64 guard=128*MiB;
            if(need){
                ++stats_.pressure_ticks;
                target_=sub(stats_.resident,need+guard);
            } else {
                // Leave a dead band before growing. Reclaim never waits for the next prompt.
                target_=std::min(cap_,stats_.resident+std::min(cap_,sub(spare,guard)));
            }
        }
        prune_locked(idle);last_poll_=now;growth_=0;
    }
    void janitor(){
        std::unique_lock<std::mutex> l(mu_);
        while(!signal_.wait_for(l,std::chrono::milliseconds(240),[&]{return done_;})){
            if(stats_.resident)policy_locked(Clock::now());
        }
    }
    bool find(std::size_t key,std::size_t bytes,byte* dst,Pending& copies){
        std::unique_lock<std::mutex> l(mu_);
        last_=Clock::now();
        if(idled_||last_-last_poll_>=std::chrono::milliseconds(120)){
            idled_=false;policy_locked(last_);
        }
        auto& s=entries_[key];touch(s);
        ++stats_.demands;stats_.requested+=bytes;
        if(!s.block||s.filling||s.size!=bytes)return false;
        ++s.readers;++stats_.hits;stats_.avoided+=bytes;
        copies.list[copies.count++]={&s,dst};
        return true;
    }
    void offer(std::size_t key,std::size_t bytes,const byte* src){
        const u64 charge=charge_of(bytes);
        std::unique_lock<std::mutex> l(mu_);
        auto& s=entries_[key];
        if(s.block||s.filling||charge>cap_)return;
        if(s.fast<2&&s.slow<3){++stats_.probation;return;}
        if(growth_>=32*MiB)policy_locked(Clock::now());
        if(charge>target_)return;
        Block block;
        while(stats_.resident+charge>target_){
            auto* v=victim(&s,false);
            if(!v){++stats_.protected_skips;return;}
            // If the old block has exactly the requested charge, it can be
            // reused without another allocation, page zeroing, or extra commit.
            if(v->charge==charge&&stats_.resident<=target_)drop(*v,&block);
            else drop(*v);
        }
        if(!block){
            block=create(std::size_t(charge));
            if(!block){++stats_.failed_alloc;target_=stats_.resident;return;}
            growth_+=charge;
        }
        s.index=active_.size();active_.push_back(key);
        s.block=std::move(block);s.size=bytes;s.charge=charge;s.filling=true;
        stats_.resident+=charge;
        stats_.peak=std::max(stats_.peak,stats_.resident);
        auto* p=s.block.get();
        l.unlock();
        std::memcpy(p,src,bytes);
        l.lock();
        s.filling=false;++stats_.inserts;
        if(stats_.resident>target_)prune_locked(false);
    }
    void report(const char* phase) const {
        const auto s=stats();
        std::fprintf(stderr,"Sunday Tide: Harbor stage=%s demands=%llu hits=%llu requested_bytes=%llu hit_bytes=%llu inserts=%llu evictions=%llu peak_bytes=%llu pressure_frees=%llu idle_frees=%llu alloc_fail=%llu source_errors=%llu file_batches=%llu saved_batches=%llu overlap_batches=%llu overlap_bytes=%llu\n",phase,
            (unsigned long long)s.demands,(unsigned long long)s.hits,(unsigned long long)s.requested,(unsigned long long)s.avoided,
            (unsigned long long)s.inserts,(unsigned long long)s.evictions,(unsigned long long)s.peak,
            (unsigned long long)s.pressure_frees,(unsigned long long)s.idle_frees,(unsigned long long)s.failed_alloc,
            (unsigned long long)s.errors,(unsigned long long)s.file_batches,(unsigned long long)s.saved_batches,
            (unsigned long long)s.overlapped_batches,(unsigned long long)s.overlapped_bytes);
    }
    const std::int64_t layers_,width_;
    u64 cap_;
    Probe probe_;
    void* ctx_;
    const bool clocked_;
    const u64 idle_ms_;
    const bool log_;
    std::vector<Slot> entries_;
    std::vector<std::size_t> active_;
    Stats stats_{};
    std::size_t hand_=0;
    u64 target_=0,tick_=0,growth_=0;
    std::chrono::steady_clock::time_point last_=Clock::now(),last_poll_=last_;
    mutable std::mutex mu_;
    std::condition_variable signal_;
    bool done_=false,idled_=false;
    std::thread worker_;
};
} // namespace strata::tide
