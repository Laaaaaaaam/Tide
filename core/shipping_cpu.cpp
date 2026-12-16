// No GPU, file mappings or model. Exercise the exact production copy queue
// and its manifest under arbitrary CPU completion order and cancellation.
#include "gguf.hpp"
#include <cstdio>
#include <fstream>
#include <numeric>
#include <random>
#include <iostream>
namespace tide {
constexpr int Width=8,K=8,E=256,AttentionBudget=2048;
}
#include "shipping.hpp"
using namespace tide;
struct Batch {
    static constexpr int BytesPerJob=768;
    std::array<std::atomic<int>,K*Width> visits;
    std::array<std::array<unsigned char,BytesPerJob>,K*Width> result{};
    int seed;
    explicit Batch(int key):seed(key){
        for(auto& x:visits)x.store(0);
    }
    unsigned char expected(int id,int i)const{return (id*11+i*33+seed*7)&255;}
};
struct Job{
    int id;
    Batch* batch;
    void load(const int&)const{
        if(batch->visits[id].fetch_add(1))std::abort();
        if((id+batch->seed)%5==0)std::this_thread::yield();
        for(int j=0;j<Batch::BytesPerJob;++j)batch->result[id][j]=batch->expected(id,j);
    }
};
int main(){
    try{
        std::mt19937 random(105711);
        int cases=0,cancellations=0,records=0,worker=0,arrivals=0,sealed=0;
        const int source=0;
        Sorter<int,Job> queue;
        for(int target:{2,4,8})for(int count=target+2;count<=K*Width;++count)
        for(int round=0;round<32;++round){
            Batch workspace(cases);
            std::array<int,K*Width> keys{};
            std::array<Band,K*Width> table{},submitted{};
            std::array<Job,K*Width> tasks{};
            for(int i=0;i<count;++i){
                tasks[i]=Job{i,&workspace};keys[i]=i;
                table[i]=Band{workspace.result[i].data(),1,{static_cast<unsigned char>(i)}};
            }
            std::shuffle(tasks.begin(),tasks.begin()+count,random);
            std::shuffle(table.begin(),table.begin()+count,random);
            Manifest group;group.set(table.data(),keys.data(),count,target);
            int committed=0;
            std::array<bool,K*Width> seen{};
            auto emit=[&](const Job& j){
                int id=j.id;
                require(!seen[id]&&workspace.visits[id].load()==1,"duplicate or premature transfer");
                seen[id]=true;
                for(int i=0;i<Batch::BytesPerJob;++i)require(workspace.result[id][i]==workspace.expected(id,i),"torn copy");
                auto split=group.arrive(id,workspace.result[id].data(),submitted.data());
                if(split.count){
                    require(split.start==committed&&split.count>=2&&split.count<=target+1,"bad transfer segment");
                    for(int k=0;k<split.count;++k){
                        auto& descriptor=submitted[split.start+k];
                        require(descriptor.data==workspace.result[descriptor.slot[0]].data(),"broken group ownership");
                    }
                    committed+=split.count;
                }
            };
            bool dynamic=round%2!=0;
            auto info=queue.supply(source,tasks.data(),count,dynamic,emit);
            require(group.complete()&&committed==count&&info.worker>=1&&info.early<=info.worker,"lost completion");
            records+=committed;worker+=info.worker;arrivals+=info.early;sealed+=group.flights;
            ++cases;
            if(round%4==3){
                Batch fresh(cases);
                for(auto& task:tasks)task.batch=&fresh;
                bool cancelled=false;
                try{queue.supply(source,tasks.data(),count,round%8==3,[](const Job&){throw 23;});}
                catch(int value){cancelled=value==23;}
                require(cancelled,"submit failure lost");
                ++cancellations;
            }
        }
        std::ofstream proof("shipping-cpu.json");
        proof<<"{\"cases\":"<<cases<<",\"cancellations\":"<<cancellations<<",\"records\":"<<records
          <<",\"worker\":"<<worker<<",\"released_before_join\":"<<arrivals<<",\"batches\":"<<sealed<<"}";
        proof.close();require(bool(proof),"save test");
        std::printf("PASS plans=%d cancelled=%d records=%d parallel=%d early=%d shipments=%d\n",cases,cancellations,records,worker,arrivals,sealed);
        return 0;
    }catch(const std::exception& ex){std::fprintf(stderr,"%s\n",ex.what());return 1;}
}