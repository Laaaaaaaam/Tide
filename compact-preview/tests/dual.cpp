// Compare paired prepacked IQ4_XS and tiled Q4_K with the stock 4x1 path used for nt>1.
// Random unaligned weights and activations, extreme -128 activations, padded strides and odd row counts.
#include "x86/dot_avx2.cpp"
#include <algorithm>
#include <vector>
#include <chrono>
#include <random>
#include <cstdio>
#include <cstring>
#include <array>
#ifndef TIDE_IQ4_DUAL_EMBEDDED
namespace strata::quant::avx2 {
#include "iq_dual.inl"
}
#endif
using namespace strata::quant::avx2;
using Clock=std::chrono::steady_clock;
using u8=uint8_t;
template<bool IQ> int trial(int cells,int span,int nt,int reps,int padding, bool timed){
    constexpr int nb=IQ?8:2;
    constexpr int bl=IQ?136:144;
    const int stride=nb*bl+padding,ys=nb*292+5;
    int nbank=timed&&reps==1?std::max(1,(1<<26)/(stride*cells)):1;
    int rows=cells*nbank;
    std::vector<u8> w(stride*rows+4096),a(ys*nt+128);
    std::mt19937 gen(534679+padding*117+nt*421+span);
    for(auto& b:w)b=uint8_t(gen());
    for(auto& b:a)b=uint8_t(gen());
    for(int r=0;r<rows;++r)for(int sb=0;sb<nb;++sb){
        uint16_t h=uint16_t(gen()%0x7800)|uint16_t((gen()%2)*0x8000);
        std::memcpy(w.data()+r*stride+bl*sb+3,&h,2);
        if constexpr(!IQ){
            h=uint16_t(gen()%0x7800)|uint16_t((gen()%2)*0x8000);
            std::memcpy(w.data()+r*stride+bl*sb+5,&h,2);
        }
    }
    for(int t=0;t<nt;++t)for(int sb=0;sb<nb;++sb){
        const float s=(float(int(gen()%1900)-950))*0.00073f;
        std::memcpy(a.data()+1+t*ys+292*sb,&s,4);
        a[1+t*ys+292*sb+4+gen()%256]=uint8_t(-128);
    }
    std::array<std::vector<float>,3> z;
    for(int i=0;i<3;++i)z[i].resize(rows*nt+9,float(i-8));
    auto run=[&](int mode){
        auto begin=Clock::now();
        for(int rep=0;rep<reps;++rep)for(int j=0;j<rows;j+=span){
            const u8* data=w.data()+size_t(j)*stride+3;
            const int n=(std::min)(span,rows-j);
            const u8* y=a.data()+1;
            float* dst=z[mode].data()+j;
            if(mode==0){
                int r=0;
                for(;r+4<=n;r+=4)for(int t=0;t<nt;++t){
                    if constexpr(IQ)dot_iq4_xs_q8_K_x4_avx2(256*nb,dst+t*rows+r,data+r*stride,stride,y+t*ys);
                    else dot_q4_K_q8_K_x4_avx2(256*nb,dst+t*rows+r,data+r*stride,stride,y+t*ys);
                }
                for(;r<n;++r)for(int t=0;t<nt;++t){
                    if constexpr(IQ)dot_iq4_xs_q8_K_opt(256*nb,dst+t*rows+r,data+r*stride,y+t*ys);
                    else dot_q4_K_q8_K_opt(256*nb,dst+t*rows+r,data+r*stride,y+t*ys);
                }
            }else{
                int t=0;
                if constexpr(IQ){
                    if(mode==2)for(;t+1<nt;t+=2)
                        tide_iq4_dual(data,stride,y+t*ys,y+(t+1)*ys,dst+t*rows,dst+(t+1)*rows,n);
                    for(;t<nt;++t)tide_iq4_rows<8>(data,stride,y+t*ys,dst+t*rows,n);
                }else for(;t<nt;++t)tide_q4k_down(data,stride,y+t*ys,dst+t*rows,n);
            }
        }
        return std::chrono::duration<double,std::micro>(Clock::now()-begin).count()/reps/nbank;
    };
    constexpr int modes=IQ?3:2;
    for(int k=0;k<modes;++k)run(k);
    for(int k=1;k<modes;++k)for(int j=0;j<rows*nt;++j)if(memcmp(&z[0][j],&z[k][j],4)!=0){
        printf("MISMATCH %d case=%d %g %g\n",j,k,z[0][j],z[k][j]);return 1;}
    for(int k=0;k<modes;++k)for(int j=rows*nt;j<rows*nt+9;++j)if(z[k][j]!=float(k-8))return 2;
    if(!timed)return 0;
    std::array<std::vector<double>,modes> elapsed;
    double med[modes];
    for(int k=0;k<11;++k)for(int i=0;i<modes;++i){
        const int f=(k+i)%modes;elapsed[f].push_back(run(f));}
    for(int k=0;k<modes;++k){auto& v=elapsed[k];std::sort(v.begin(),v.end());med[k]=v[v.size()/2];}
    printf("%s n=%d span=%d count=%d mem=%.1fMiB old=%.3fus tiled=%.3fus -> %.3fx",
        IQ?"IQ4_XS":"Q4_K",nt,span,rows*nt,w.size()/1048576.0,med[0],med[1],med[0]/med[1]);
    if constexpr(IQ)printf(" paired=%.3fus -> %.3fx",med[2],med[0]/med[2]);puts(" exact");fflush(stdout);
    return 0;
}
int main(){
    for(int nt=1;nt<=16;++nt)for(int span:{1,3,7,16,67})for(int padding:{0,9}){
        if(trial<true>(213,span,nt,1,padding,false) || trial<false>(381,span,nt,1,padding,false))return 1;
    }
    puts("PASS unaligned, padded, odd tails, 320 cases");
    for(int reps:{45,1})for(int nt:{2,4})for(int span:{16,64}){
        if(trial<true>(512,span,nt,reps,0,true) || trial<false>(2048,span,nt,reps,0,true))return 1;
    }
    return 0;
}
