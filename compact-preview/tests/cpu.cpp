// Accuracy and timing of the new implementation against the exact upstream source, not itself.
// Do not use microbenchmarks as a proxy for complete model speed. Use tools/measure.py for that.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#include <cstdint>
#include <immintrin.h>
#include "q4s_cpu_kern.hpp"
#include "q4_moe_cpu.hpp"
namespace strata::kernels::cpu::q4s {
using strata::q4lite::cpu::Rdna23Tables;
void old_dot_rows(int,int,float,const uint8_t*,int,int,int,const float*const*,int,const Rdna23Tables&,const uint8_t*,float*,int,int);
}
using namespace strata::q4lite;
using namespace strata::q4lite::cpu;
using namespace strata::kernels::cpu::q4s;
using Clock=std::chrono::steady_clock;
int main(){
  Rdna23Tables tbl{};uint8_t book[2048]={};build_e8p_codebook(book);
  std::memcpy(tbl.e8p_u64,book,sizeof(book)); static TideTables lut; if(!lut.build(book))return 2;
  for(int u=0;u<256;++u)tbl.div255[u]=float(u)/255.0f;
  alignas(64) float xt[16][2048]; const float* ptr[16];
  std::mt19937 gen(749302);
  for(int t=0;t<16;++t){ptr[t]=xt[t];for(auto& v:xt[t])v=float(int(gen()%20001)-10000)*0.00012f;}
  uint64_t elements=0, calls=0;
  for(int code: {7,3,4,5,2,6,8}){
    for(int nsb:{8,2}){
      const int rows=nsb==8?1024:2048;
      const int stride=rows+5;
      const int len=sb_bytes(code)*nsb*rows;
      std::vector<uint8_t> w(len+64);
      for(auto& b:w)b=uint8_t(gen());
      for(int i=0;i<len;i+=sb_bytes(code)){
        const uint16_t h=uint16_t(gen()%0x7800) | ((gen()&1)?0x8000:0);
        std::memcpy(w.data()+i,&h,2);
        if(code==7){
          for(int j=0;j<32;++j){
            const uint16_t packed=uint16_t((i/70)*32+j);
            std::memcpy(w.data()+i+6+j*2,&packed,2);
          }
        }
      }
      std::vector<float>a(stride*16,-167.f),b(stride*16,-167.f);
      for(int count:{1,2,3,4,5,7,8,16}){
        for(int ext=0;ext<1;ext++){
          const auto* extra=book;
          old_dot_rows(code,sb_bytes(code),sk_half(code),w.data(),3,rows-4,nsb,ptr,count,tbl,extra,a.data(),stride,2);
          avx2_dot_rows(code,sb_bytes(code),sk_half(code),w.data(),3,rows-4,nsb,ptr,count,tbl,extra,b.data(),stride,2,&lut);
          ++calls;
          for(size_t i=0;i<a.size();++i)if(std::memcmp(&a[i],&b[i],4)){
            std::printf("MISMATCH code=%d nsb=%d nt=%d external=%d index=%zu %.10g vs %.10g\n",code,nsb,count,ext,i,a[i],b[i]);return 1;
          }
          elements+=uint64_t(rows-7)*count;
        }
      }
      if (code==2||code==6||code==8)continue;
      for(int nt:{1,4}){
        auto measure=[&](bool base,std::vector<float>& r){
          auto t0=Clock::now();
          for(int rep=0;rep<8;++rep) {if(base) old_dot_rows(code,sb_bytes(code),sk_half(code),w.data(),0,rows,nsb,ptr,nt,tbl,book,r.data(),stride,0); else avx2_dot_rows(code,sb_bytes(code),sk_half(code),w.data(),0,rows,nsb,ptr,nt,tbl,book,r.data(),stride,0,&lut); }
          return std::chrono::duration<double,std::micro>(Clock::now()-t0).count()/8;
        };
        std::vector<double>x,y;
        for(int rep=0;rep<11;++rep){
          if(rep%2==0){x.push_back(measure(true,a));y.push_back(measure(false,b));}
          else{y.push_back(measure(false,b));x.push_back(measure(true,a));}
        }
        std::sort(x.begin(),x.end());std::sort(y.begin(),y.end());
        std::printf("code=%d K=%d nt=%d stock_us=%.3f test_us=%.3f ratio=%.3fx\n",code,nsb*256,nt,x[5],y[5],x[5]/y[5]);fflush(stdout);
      }
    }
  }
  std::printf("PASS exact %llu outputs across %llu calls\n",(unsigned long long)elements,(unsigned long long)calls);
}
