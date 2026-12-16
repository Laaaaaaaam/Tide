// MIT. Standalone correctness tests. No model, no API, no personal inputs.
#include "tide_harbor.hpp"
#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <fstream>
#include <string>
#include <random>
using H=strata::tide::Harbor;
using u64=H::u64;
using byte=H::byte;
static std::atomic<unsigned> checks{0};
#define CHECK(x) do { if(!(x)){std::fprintf(stderr,"FAIL line %d: %s\n",__LINE__,#x);std::exit(2);}++checks;}while(0)
struct Fill {std::size_t v;std::int64_t layer,e;byte* dst;};
struct Fake {
    std::atomic<unsigned> state{0};
    static bool sample(void* a,H::Room& r){
        const auto p=static_cast<Fake*>(a)->state.load();
        r={16384*H::MiB,12288*H::MiB,16384*H::MiB};
        if(p==1)r.physical=6900*H::MiB;
        if(p==2)r.commit=4096*H::MiB;
        if(p==3)r.working=256*H::MiB;
        return p!=4;
    }
};
struct Corpus {
    std::vector<u64> sizes;
    std::vector<std::vector<byte>> truth;
    std::size_t width;
    std::atomic<u64> reads{0};
    std::atomic<bool> fail{false};
    Corpus(std::vector<u64> lengths,std::size_t n,unsigned seed=199):sizes(lengths),width(n){
        std::mt19937 rng(seed);
        for(u64 len:sizes)for(std::size_t i=0;i<n;i++){
            truth.emplace_back(std::size_t(len));for(auto& v:truth.back())v=byte(rng());
        }
    }
    bool run(H& tier,const std::vector<unsigned>& ids,bool decode=true,bool succeed=true){
        std::vector<Fill> work;
        std::vector<std::vector<byte>> destinations;
        for(auto key:ids) {
            const auto l=key/width,x=key%width;
            destinations.emplace_back(sizes[l]+64,byte(0xcd));
            work.push_back({key,std::int64_t(l),std::int64_t(x),destinations.back().data()+32});
        }
        auto source=[&](const Fill* fills,std::size_t n){
            for(std::size_t i=0;i<n;i++){
                const auto& f=fills[i];const auto key=f.layer*width+f.e;
                CHECK(key==f.v);++reads;
                if(fail.load()){
                    std::memset(f.dst,0x12,std::size_t(sizes[f.layer]/2));return false;
                }
                std::memcpy(f.dst,truth.at(key).data(),sizes[f.layer]);
            }
            return true;
        };
        const bool got=tier.read(decode,work.data(),work.size(),sizes,source);
        CHECK(got==succeed);
        if(!got)return false;
        for(std::size_t i=0;i<work.size();i++){
            const auto& dst=destinations.at(i);
            CHECK(std::memcmp(work[i].dst,truth.at(ids[i]).data(),truth.at(ids[i]).size())==0);
            CHECK(std::all_of(dst.begin(),dst.begin()+32,[](byte b){return b==0xcd;}));
            CHECK(std::all_of(dst.end()-32,dst.end(),[](byte b){return b==0xcd;}));
        }
        return true;
    }
};
void basic(){
    Fake sim;
    CHECK(!H::valid_dimensions(-2,3));CHECK(!H::valid_dimensions(0,2));CHECK(!H::valid_dimensions(200000,200000));
    CHECK(H::valid_dimensions(40,256));
    Corpus c({1,13,204,65737,173013},7);
    H cache(5,7,4*H::MiB,&Fake::sample,&sim,false);
    std::vector<unsigned> sample{0,10,17,24,34};
    c.run(cache,sample,false);c.run(cache,sample,false);
    CHECK(!cache.stats().demands&&!cache.stats().resident&&c.reads==10);
    c.run(cache,sample);CHECK(!cache.stats().resident&&c.reads==15);
    c.run(cache,sample);CHECK(cache.stats().inserts==sample.size()&&c.reads==20);
    c.run(cache,sample);CHECK(cache.stats().hits==5&&c.reads==20);
    c.run(cache,{0,1,2,17,24,10,34});CHECK(c.reads==22);
    c.run(cache,sample,false);CHECK(c.reads==27);
    c.fail=true;c.run(cache,{34,1,2,0},true,false);
    const auto invalid=cache.stats();CHECK(invalid.inserts==5&&invalid.errors==1);
    c.fail=false;const auto count=c.reads.load();c.run(cache,{1,2});CHECK(c.reads==count+2);
    c.run(cache,{2,1,2,0});CHECK(c.reads==count+2);
    c.run(cache,std::vector<unsigned>(65,0));CHECK(c.reads==count+67); // bounded fallback
    byte destination[8]={};
    Fill f{0,0,-1,destination};bool invoked=false;
    auto never=[&](const Fill*,std::size_t){invoked=true;return true;};
    CHECK(!cache.read(true,&f,1,c.sizes,never));f.e=7;CHECK(!cache.read(true,&f,1,c.sizes,never));
    f.layer=5;f.e=1;CHECK(!cache.read(true,&f,1,c.sizes,never));
    f.layer=0;f.dst=nullptr;CHECK(!cache.read(true,&f,1,c.sizes,never));CHECK(!invoked);
    CHECK(cache.stats().bad_shape==4);CHECK(cache.stats().peak<=4*H::MiB);
    // Address, geometry and numeric IDs are not a global cache identity.
    Corpus other(c.sizes,c.width,3344);H distinct(5,7,4*H::MiB,&Fake::sample,&sim,false);
    other.run(distinct,sample);CHECK(other.reads==5);
    CHECK(c.truth[34]!=other.truth[34]);
    H off(5,7,0,&Fake::sample,&sim,false);
    for(int i=0;i<6;i++)other.run(off,sample);
    CHECK(!off.stats().demands&&!off.stats().resident);
}
void admission(){
    Fake sim; Corpus c({257},512);
    H cache(1,512,4*65536,&Fake::sample,&sim,false);
    for(int i=0;i<16;i++) c.run(cache,{5,9,21,44});
    const auto before=cache.stats();
    CHECK(before.inserts==4&&before.resident==4*65536);
    for(int i=80;i<512;i++)c.run(cache,{unsigned(i)});
    c.run(cache,{5,9,21,44});
    CHECK(cache.stats().evictions==0&&cache.stats().hits==before.hits+4);
    for(int i=0;i<60;i++)c.run(cache,{180,224,326,501});
    const auto phase=cache.stats();CHECK(phase.evictions>=4);
    c.run(cache,{180,224,326,501});CHECK(cache.stats().hits==phase.hits+4);
    CHECK(cache.stats().peak<=4*65536);
    for(unsigned pressure=1;pressure<=4;pressure++){
        sim.state=pressure;cache.refresh();CHECK(cache.stats().resident==0&&cache.limit()==0);
        c.run(cache,{5,9,21,44});CHECK(cache.stats().resident==0);
        sim.state=0;cache.refresh();
        c.run(cache,{5,9,21,44});c.run(cache,{5,9,21,44});CHECK(cache.stats().resident>0);
    }
    CHECK(cache.stats().pressure_frees>=4*65536);
    H tiny(1,512,1,&Fake::sample,&sim,false);for(int i=0;i<5;i++)c.run(tiny,{0});
    CHECK(tiny.stats().resident==0);
}
void threads(){
    Fake sim;Corpus c({8193,24583},24);
    H cache(2,24,1048576,&Fake::sample,&sim,true);
    auto worker=[&](unsigned seed){
        std::mt19937 rng(seed);
        for(int i=0;i<620;i++){
            auto k=[&](){return unsigned(rng()%48);};
            c.run(cache,{k(),k(),k(),k()},i%11!=0);
            if(seed==192&&i%61==0){sim.state=2;cache.refresh();sim.state=0;cache.refresh();}
        }
    };
    std::thread t(worker,192);worker(183);t.join();
    CHECK(cache.stats().peak<=1048576);CHECK(cache.stats().hits>0);
    CHECK(cache.stats().pressure_ticks>0&&!cache.stats().errors);
}
void overlap(){
    Fake sim;H cache(1,5,H::MiB,&Fake::sample,&sim,false);
    Corpus c({4097},5);
    c.run(cache,{0,1});c.run(cache,{0,1});
    std::array<std::vector<byte>,3> out;
    std::array<Fill,3> work;
    for(unsigned i=0;i<3;i++){
        out[i].resize(4097,0xab);
        work[i]={i,0,int(i),out[i].data()};
    }
    bool submitted=false,lease_protected=false;
    auto overlap=[&](const Fill* misses,std::size_t n,void (*while_waiting)(void*),void* user){
        CHECK(n==1&&misses[0].e==2);
        CHECK(out[0]!=c.truth[0]&&out[1]!=c.truth[1]); // launch before copy
        CHECK(while_waiting&&user);
        submitted=true;
        sim.state=1;cache.refresh(); // no lock inversion; eviction must wait on these leases
        lease_protected=cache.stats().resident==2*65536;
        while_waiting(user);
        CHECK(out[0]==c.truth[0]&&out[1]==c.truth[1]);
        CHECK(!cache.stats().resident);
        std::memcpy(misses[0].dst,c.truth[2].data(),4097);
        return true;
    };
    CHECK(cache.read_pipelined(true,work.data(),3,c.sizes,overlap));
    CHECK(submitted&&lease_protected&&out[2]==c.truth[2]);
    auto first=cache.stats();
    CHECK(first.overlapped_batches==1&&first.overlapped_bytes==8194);
    sim.state=0;cache.refresh();c.run(cache,{0,1});c.run(cache,{0,1});
    work[2].e=3;
    auto fail=[&](const Fill*,std::size_t,void(*)(void*),void*){return false;};
    CHECK(!cache.read_pipelined(true,work.data(),3,c.sizes,fail));
    CHECK(cache.stats().errors==1);
    auto interrupt=[&](const Fill*,std::size_t,void(*)(void*),void*)->bool{throw 7;};
    bool caught=false;
    try{cache.read_pipelined(true,work.data(),3,c.sizes,interrupt);}catch(int cc){caught=cc==7;}
    CHECK(caught);
    sim.state=3;cache.refresh();CHECK(!cache.stats().resident);
}
void win(){
#if defined(_WIN32)
    CHECK(_putenv_s("TIDE_HARBOR_MIB","99999")==0);CHECK(!H::open(2,10));
    CHECK(_putenv_s("TIDE_HARBOR_MIB","3xx")==0);CHECK(!H::open(2,10));
    CHECK(_putenv_s("TIDE_HARBOR_MIB","0")==0);CHECK(!H::open(2,10));
    CHECK(_putenv_s("TIDE_HARBOR_MIB","4")==0);
    auto live=H::open(2,10);CHECK(live);
    Corpus c({113,6176},10);
    for(int i=0;i<4;i++)c.run(*live,{2,4,13,14});
    CHECK(live->stats().peak<=4*H::MiB);
    if(live->limit()>=4*65536)CHECK(live->stats().hits>0);
    CHECK(_putenv_s("TIDE_HARBOR_MIB","")==0);
#endif
}
// Optional check against 3 immutable expert blobs from the already verified local IQ4 file.
// Neither prompts nor weights are saved. It does not invoke an inference engine.
void local_blobs(const char* native,const char* manifest) {
    struct Offsets {u64 gate,up,down;};
    std::array<Offsets,40> offsets{};
    std::ifstream data(native,std::ios::binary),index(manifest);
    std::string line;
    CHECK(data&&index);CHECK(bool(std::getline(index,line)));
    CHECK(line.find("strata native experts v3")!=std::string::npos);
    const u64 per=1703936,gu=557056,dn=589824;
    for(u64 i=0;i<40;i++){
        u64 l,g,d,start,blob;
        auto& role=offsets[i];
        CHECK(bool(index>>l>>g>>d>>start>>blob>>role.gate>>role.up>>role.down));
        CHECK(l==i&&g==23&&d==12&&start==l*per*256&&blob==per);
        CHECK(role.up-role.gate==gu*256);
    }
    const std::vector<u64> sizes(40,per);
    Fake sim;H cache(40,256,8*H::MiB,&Fake::sample,&sim,false);
    std::array<std::vector<byte>,3> out={std::vector<byte>(per),std::vector<byte>(per),std::vector<byte>(per)};
    std::array<Fill,3> ids={Fill{0,0,0,out[0].data()},Fill{1,19,128,out[1].data()},Fill{2,39,255,out[2].data()}};
    unsigned read_count=0;
    auto disk=[&](const Fill* req,std::size_t n){
        for(std::size_t j=0;j<n;j++){
            const auto& f=req[j];
            auto& off=offsets[f.layer];++read_count;
            const auto one=[&](u64 base,u64 size,u64 pos){
                data.seekg(std::streamoff(base+u64(f.e)*size),std::ios::beg);
                data.read(reinterpret_cast<char*>(f.dst+pos),std::streamsize(size));
                CHECK(data.gcount()==std::streamsize(size)&&bool(data));
            };
            one(off.gate,gu,0);one(off.up,gu,gu);one(off.down,dn,2*gu);
        }
        return true;
    };
    CHECK(cache.read(false,ids.data(),ids.size(),sizes,disk));
    const auto reference=out;
    for(unsigned i=0;i<4;++i){
        for(auto& w:out)std::fill(w.begin(),w.end(),byte(0xcc));
        CHECK(cache.read(true,ids.data(),ids.size(),sizes,disk));
        CHECK(reference==out);
    }
    auto info=cache.stats();
    CHECK(read_count==9&&info.hits==6&&info.avoided==per*6);
    std::printf("Harbor GGUF PASS: IQ4_XS gate/up + Q4_K down; layers/IDs 0/0 19/128 39/255, %llu distinct bytes, 6 byte-exact cache hits, peak %llu bytes.\n",
                (unsigned long long)(3*per),(unsigned long long)info.peak);
}
void idle(){
    Fake sim;
    Corpus c({4097},4);H tier(1,4,2*H::MiB,&Fake::sample,&sim,false,4);
    c.run(tier,{0,1});c.run(tier,{0,1});CHECK(tier.stats().resident>0);
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    tier.refresh();CHECK(!tier.stats().resident&&tier.stats().idle_frees>0);
    c.run(tier,{0,1});c.run(tier,{0,1});CHECK(tier.stats().resident>0);
}
int main(int argc,char** argv){
    if(argc==3)local_blobs(argv[1],argv[2]);
    idle();
    basic();admission();threads();overlap();win();
    std::printf("Harbor PASS: %u invariant checks incl mixed sizes, prefill isolation, immutable-source scope, failed IO, scan resistance, phase change, three pressure modes and probe loss, race replay, interleaved read/copy and interrupted batches.\n",checks.load());
}
