// Sunday Tide IQ4_XS uses Q4_K for every routed DOWN matrix.
// The scale and minimum bytes are isolated with four packed operations per plane,
// not expanded into a per-row stack array. Sums are still rounded in stock order.
#define TIDE_Q4K_EMBEDDED 1
#if defined(_MSC_VER)
#define TIDE_Q4K_FORCE static __forceinline
#else
#define TIDE_Q4K_FORCE static inline __attribute__((always_inline))
#endif
struct TideQ4KAct {
    const uint8_t* y[2];
    __m256i sums[2];
    __m128 d[2];
};
TIDE_Q4K_FORCE TideQ4KAct tide_q4k_prepare(const uint8_t* a){
    TideQ4KAct z{};
    for(int k=0;k<2;++k) {
        const auto* p=a+292*k;
        z.y[k]=p+4;
        const auto b=d2_::ld256(p+260);
        z.sums[k]=_mm256_add_epi16(b,_mm256_srli_epi32(b,16));
        z.d[k]=_mm_set1_ps(d2_::ldf(p));
    }
    return z;
}
template<int K>
TIDE_Q4K_FORCE __m256i tide_q4k_scale(__m256i s){
    return _mm256_shuffle_epi8(s,_mm256_set1_epi16(short(0x0100+K*0x0202)));
}
template<int G>
TIDE_Q4K_FORCE void tide_q4k_group(const uint8_t* w,const uint8_t* y,__m256i scales,__m256i& s0,__m256i& s1){
    const auto q=d2_::ld256(w+32*G);
    const auto lo=_mm256_and_si256(q,_mm256_set1_epi8(15));
    const auto hi=_mm256_and_si256(_mm256_srli_epi16(q,4),_mm256_set1_epi8(15));
    s0=_mm256_add_epi32(s0,d2_::madd_group(lo,d2_::ld256(y+64*G),tide_q4k_scale<2*G>(scales)));
    s1=_mm256_add_epi32(s1,d2_::madd_group(hi,d2_::ld256(y+64*G+32),tide_q4k_scale<2*G+1>(scales)));
    if constexpr(G<3)tide_q4k_group<G+1>(w,y,scales,s0,s1);
}
template<int K>
TIDE_Q4K_FORCE void tide_q4k_block(const uint8_t* b,const TideQ4KAct& a,__m256& ac,__m256& am){
    const auto lx=_mm_loadl_epi64((const __m128i*)(b+4));
    const auto u2=_mm_cvtsi32_si128((int)d2_::ld32(b+12));
    const auto hi4=_mm_and_si128(_mm_unpacklo_epi32(u2,_mm_srli_epi16(u2,4)),_mm_set1_epi8(15));
    const auto hi2=_mm_and_si128(_mm_srli_epi16(lx,2),_mm_set1_epi8(0x30));
    const auto sm=_mm_unpacklo_epi32(_mm_and_si128(lx,_mm_set1_epi8(63)),_mm_or_si128(hi2,hi4));
    const auto sc=_mm256_broadcastsi128_si256(_mm_cvtepu8_epi16(sm));
    const auto mn=_mm256_cvtepu8_epi32(_mm_srli_si128(sm,8));
    const auto mv=_mm256_madd_epi16(a.sums[K],mn);
    const auto minpair=_mm256_add_epi32(mv,_mm256_srli_epi64(mv,32));
    const auto deltas=_mm_mul_ps(_mm_cvtph_ps(_mm_cvtsi32_si128(int(d2_::ld32(b)))),a.d[K]);
    __m256i s0=_mm256_setzero_si256(),s1=s0;
    tide_q4k_group<0>(b+16,a.y[K],sc,s0,s1);
    const auto scaled=_mm256_broadcastss_ps(deltas);
    const auto mind=_mm256_broadcastss_ps(_mm_shuffle_ps(deltas,deltas,0x55));
    ac=_mm256_fmadd_ps(scaled,_mm256_cvtepi32_ps(_mm256_add_epi32(s0,s1)),ac);
    am=_mm256_fmadd_ps(mind,_mm256_cvtepi32_ps(minpair),am);
}
static void tide_q4k_down(const uint8_t* w,size_t stride,const uint8_t* a,float* out,int rows){
    const auto z=tide_q4k_prepare(a);
    for(int r=0;r<rows;++r){
        const auto* b=w+stride*r;
        if(r+2<rows)d2_::prefetch2(b+stride*2);
        __m256 ac=_mm256_setzero_ps(),am=ac;
        tide_q4k_block<0>(b,z,ac,am);tide_q4k_block<1>(b+144,z,ac,am);
        out[r]=d2_::tree8(ac)-d2_::tree4_even(am);
    }
}
#undef TIDE_Q4K_FORCE
