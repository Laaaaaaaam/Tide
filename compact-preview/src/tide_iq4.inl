#define TIDE_IQ4_EMBEDDED 1
// Sunday Tide. IQ4_XS x Q8_K, one token. Pre-permute the shared activation, not every weight row.
// Include inside strata::quant::avx2 after d2_. The float order and the -128 signed wrap match Strata.
struct alignas(64) TideIQ4Act {
    __m256i v[8][8];
    float scale[8];
};
#if defined(_MSC_VER)
#define TIDE_FORCE static __forceinline
#else
#define TIDE_FORCE static inline __attribute__((always_inline))
#endif
TIDE_FORCE void tide_iq4_prepare(const uint8_t* a, int nb, TideIQ4Act& z) {
    for (int b=0; b<nb; ++b) {
        const auto* p=a+292*b;
        z.scale[b]=d2_::ldf(p);
        for(int k=0; k<4; ++k){
            const auto* q=p+4+64*k;
            const __m256i y0=d2_::ld256(q);
            const __m256i y1=d2_::ld256(q+32);
            z.v[b][2*k]=_mm256_permute2x128_si256(y0,y1,0x20);
            z.v[b][2*k+1]=_mm256_permute2x128_si256(y0,y1,0x31);
        }
    }
}
template<int K>
TIDE_FORCE void tide_iq4_pair(const uint8_t* b,const __m256i* y,__m256i scales,__m256i book,__m256i& s0,__m256i& s1){
    // Broadcast adjacent signed 16-bit scales into the low and high halves of one vector.
    constexpr int base=4*K;
    const __m256i perm=_mm256_set_m128i(_mm_set1_epi16(short(0x0302+0x0101*base)),_mm_set1_epi16(short(0x0100+0x0101*base)));
    const __m256i sc=_mm256_shuffle_epi8(scales,perm);
    const __m256i raw=d2_::ld256(b+8+32*K);
    const __m256i m4=_mm256_set1_epi8(15);
    const __m256i lo=_mm256_shuffle_epi8(book,_mm256_and_si256(raw,m4));
    const __m256i hi=_mm256_shuffle_epi8(book,_mm256_and_si256(_mm256_srli_epi16(raw,4),m4));
    s0=_mm256_add_epi32(s0,d2_::madd_group(_mm256_abs_epi8(lo),_mm256_sign_epi8(y[2*K],lo),sc));
    s1=_mm256_add_epi32(s1,d2_::madd_group(_mm256_abs_epi8(hi),_mm256_sign_epi8(y[2*K+1],hi),sc));
    if constexpr(K<3)tide_iq4_pair<K+1>(b,y,scales,book,s0,s1);
}
template<int NB>
TIDE_FORCE float tide_iq4_row(const uint8_t* w, const TideIQ4Act& y){
    const __m256i book=_mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)kvalues_iq4nl));
    __m256 total=_mm256_setzero_ps();
    for(int i=0;i<NB;++i){
        const auto* b=w+136*i;
        const __m256i sc=_mm256_broadcastsi128_si256(d2_::iq4_xs_scales(b));
        __m256i s0=_mm256_setzero_si256(),s1=s0;
        tide_iq4_pair<0>(b,y.v[i],sc,book,s0,s1);
        const __m256i restored=_mm256_add_epi32(_mm256_permute2x128_si256(s0,s1,0x20),
                                               _mm256_permute2x128_si256(s0,s1,0x31));
        total=d2_::acc_step(total,h2f(d2_::ld16(b))*y.scale[i],restored);
    }
    return d2_::tree8(total);
}
template<int NB>
static void tide_iq4_rows(const uint8_t* w,size_t stride,const uint8_t* a,float* out,int rows){
    TideIQ4Act y;tide_iq4_prepare(a,NB,y);
    for(int r=0;r<rows;++r){
        if(r+2<rows)d2_::prefetch2(w+stride*(r+2));
        out[r]=tide_iq4_row<NB>(w+stride*r,y);
    }
}
#undef TIDE_FORCE
