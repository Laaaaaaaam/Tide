// Sunday Tide, Qwen4 Q4S. Baseline-ISA setup, never called by another CPU architecture.
// user:许愿一个比strata还要好的推理引擎+(把 Q4S 解码从逐权重标量展开改为 AVX2 直接读块，不改量化、不改累加顺序。)
#pragma once
#include <cstdint>
namespace strata::kernels::cpu::q4s {
struct alignas(64) TideTables {
    alignas(64) int e8p_nibble[65536];
    alignas(64) int plane4[256];
    // Section 1 uses magnitudes 0..4. Reject a noncanonical custom table rather than truncating.
    bool build(const uint8_t* book) {
        for (int i=0;i<2048;++i) if (book[i]>7) return false;
        for (unsigned hi=0;hi<256;++hi) {
            unsigned mask=0;
            for (unsigned j=0;j<8;++j) mask|=((hi>>j)&1u)<<(4*j);
            plane4[hi]=static_cast<int>(mask);
            for (unsigned lo=0;lo<256;++lo) {
                unsigned z=0;
                for (unsigned j=0;j<8;++j) {
                    unsigned m=book[8*lo+j];
                    z|=(((hi>>j)&1u)?8u-m:8u+m)<<(4*j);
                }
                e8p_nibble[lo+256*hi]=static_cast<int>(z);
            }
        }
        return true;
    }
};
}
