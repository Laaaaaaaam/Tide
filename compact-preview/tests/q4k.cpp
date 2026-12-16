// Standalone oracle and microbenchmark. The stock dot and our row dispatch coexist.
#include "x86/dot_avx2.cpp"
#include <algorithm>
#include <vector>
#include <chrono>
#include <random>
#include <cstdio>
#include <cstring>
#ifndef TIDE_Q4K_EMBEDDED
namespace strata::quant::avx2 {
#include "tide_q4k.inl"
}
#endif
using namespace strata::quant::avx2;
using Clock=std::chrono::steady_clock;
using u8=uint8_t;
template<int NB> int trial(int rows,int span,int reps,bool large){
    int len=NB*144;
    int banks=large?std::max(1,(1<<26)/(len*rows)):1;
    std::vector<u8> w(len*rows*banks+4096),a(292*NB+128);
    std::mt19937 gen(75479);
    for(auto& b:w)b=uint8_t(gen());
    for(auto& b:a)b=uint8_t(gen());
    for(int sb=0;sb<rows*NB*banks;++sb){
        uint16_t h=uint16_t(gen()%0x7800)|uint16_t((gen()%2)*0x8000);
        std::memcpy(w.data()+144*sb+3,&h,2);
        h=uint16_t(gen()%0x7800)|uint16_t((gen()%2)*0x8000);
        std::memcpy(w.data()+144*sb+5,&h,2);
    }
    for(int sb=0;sb<NB;++sb){
        const float s=(float(int(gen()%1900)-950))*0.00073f;
        std::memcpy(a.data()+1+292*sb,&s,4);
        a[1+292*sb+4]=-128;
    }
    std::vector<float> old(rows*banks,-0.1f),neu(rows*banks,-0.2f);
    auto run=[&](bool isNew){
        auto begin=Clock::now();
        for(int rep=0;rep<reps;++rep)for(int j=0;j<rows*banks;j+=span){
            const u8* data=w.data()+size_t(j)*len+3;
            const u8* y=a.data()+1;
            if(isNew)tide_q4k_down(data,len,y,neu.data()+j,span);
            else for(int r=0;r<span;++r)dot_q4_K_q8_K_opt(256*NB,&old[j+r],data+r*len,y);
        }
        return std::chrono::duration<double,std::micro>(Clock::now()-begin).count()/reps/banks;
    };
    run(false);run(true);
    for(size_t j=0;j<old.size();++j)if(memcmp(&old[j],&neu[j],4)!=0){printf("MISMATCH %zu %g %g\n",j,old[j],neu[j]);return 1;}
    std::vector<double> before,after;
    for(int k=0;k<13;++k){ if(k%2){ before.push_back(run(false)); after.push_back(run(true)); }else{ after.push_back(run(true));before.push_back(run(false)); } }
    std::sort(before.begin(),before.end());std::sort(after.begin(),after.end());
    printf("Q4_K K=%d cells=%zu span=%d MiB=%.2f original=%.3f us test=%.3f us ratio=%.3fx exact\n",256*NB,old.size(),span,w.size()/1048576.0,before[6],after[6],before[6]/after[6]);fflush(stdout);
    return 0;
}
int main(){
    for(bool large:{false,true})for(int span:{16,64,128}){
        if(trial<2>(2048,span,large?1:80,large))return 1;

    }
    return 0;
}
