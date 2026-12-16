#pragma once
#include "dispatch.hpp"
#include <thread>
#include <condition_variable>
#include <mutex>
#include <atomic>
namespace tide {
// A copy-only worker. The coordinator continues to own all GPU work, cache
// placement, launches and error handling. Pending task storage is always leased
// until join_copy, including when the GPU submit callback throws.
template<class Source,class Task>
class Sorter {
    std::mutex lock;
    std::condition_variable ready;
    const Source* src=nullptr;
    const Task* first=nullptr;
    int n=0;
    bool stop=false,split=false;
    std::atomic<int> next{0},published{0};
    std::array<int,K*Width> sealed{};
    std::thread worker;
    int claim(){return next.fetch_add(1,std::memory_order_relaxed);}
    void loop(){
#ifdef _WIN32
        SetThreadPriority(GetCurrentThread(),THREAD_PRIORITY_BELOW_NORMAL);
#endif
        std::unique_lock<std::mutex> guard(lock);
        for(;;){
            ready.wait(guard,[this]{return n!=0||stop;});
            if(stop)return;
            int count=n;auto e=src;auto p=first;bool steal=split;
            guard.unlock();
            if(steal){
                int completed=0;
                for(int j=1;j<count;j=claim()){
                    p[j].load(*e);
                    sealed[completed]=j;
                    published.store(++completed,std::memory_order_release);
                }
            }else for(int j=0;j<count;++j)p[j].load(*e);
            guard.lock();n=0;ready.notify_one();
        }
    }
    void begin(const Source& e,const Task* p,int count,bool dynamic){
        {std::lock_guard<std::mutex> guard(lock);
            require(!n&&count>0&&count<=K*Width,"invalid copy queue");
            if(dynamic){next.store(2,std::memory_order_relaxed);published.store(0,std::memory_order_relaxed);}
            src=&e;first=p;n=count;split=dynamic;
        }
        ready.notify_one();
    }
    void join_copy(){
        std::unique_lock<std::mutex> guard(lock);
        ready.wait(guard,[this]{return n==0;});
    }
public:
    struct Record {int worker=0,early=0;};
    Sorter():worker([this]{loop();}){}
    ~Sorter(){
        {std::lock_guard<std::mutex> guard(lock);stop=true;}
        ready.notify_one();
        if(worker.joinable())worker.join();
    }
    template<class Emit>
    Record supply(const Source& e,const Task* p,int count,bool dynamic,Emit emit){
        require(count>=2&&count<=K*Width,"split copy bound");
        if(!dynamic){
            int main=(count+1)/2;
            begin(e,p+main,count-main,false);
            try{
                for(int j=0;j<main;++j){p[j].load(e);emit(p[j]);}
            }catch(...){join_copy();throw;}
            join_copy();
            for(int j=main;j<count;++j)emit(p[j]);
            return {count-main,0};
        }
        int retired=0;
        auto drain=[&](){
            int limit=published.load(std::memory_order_acquire);
            while(retired<limit)emit(p[sealed[retired++]]);
        };
        begin(e,p,count,true);
        try{
            for(int j=0;j<count;j=claim()){
                p[j].load(e);emit(p[j]);drain();
            }
            drain();
        }catch(...){join_copy();throw;}
        int early=retired;
        join_copy();drain();
        return {retired,early};
    }
};
// CPU manifest for the late partition. The copy order is deliberately free
// to change. Each parcel must map to exactly one band, and that band's original
// token slots continue to define the final reduction order.
struct Manifest {
    static constexpr int MaxFlights=K*Width/2;
    struct Flight {int start,count;};
    std::array<int,E> where{};
    std::array<Band,K*Width> late{};
    int target=0,size=0,posted=0,dispatched=0,flights=0;
    static bool enabled(int late,int grain){return grain>=2&&late>=grain+2;}
    void set(const Band* plan,const int* keys,int count,int grain){
        require((grain==2||grain==4||grain==8)&&count<=K*Width&&enabled(count,grain),"invalid shipping policy");
        size=count;target=grain;
        for(int i=0;i<count;++i){
            const Band& band=plan[i];
            require(band.used>=1&&band.used<=Width&&band.slot[0]<K*Width,"bad shipping group");
            int id=keys[band.slot[0]]%E;
            require(id>=0&&!where[id],"duplicate shipping group");
            where[id]=i+1;late[i]=band;
        }
    }
    Flight arrive(int id,Bytes ptr,Band* output){
        require(id>=0&&id<E&&where[id]&&posted<size,"unknown or duplicate shipment");
        const Band& band=late[where[id]-1];
        require(band.data==ptr,"misdirected weight DMA");
        output[posted++]=band;where[id]=0;
        // Avoid an isolated last group whenever possible.
        if(posted<size&&(posted-dispatched<target||size-posted<2))return {0,0};
        Flight item{dispatched,posted-dispatched};
        require(item.count>=2&&flights<MaxFlights,"invalid shipping boundary");
        ++flights;dispatched=posted;
        return item;
    }
    bool complete()const{return posted==size&&dispatched==size&&flights>=2;}
};
} // namespace tide