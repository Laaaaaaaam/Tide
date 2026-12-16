// AVX2 + FMA + F16C. No startup code in this translation unit; it is entered via cpu_avx2_ok().
// The 32 original lanes stay in groups of eight. Every lane still performs all 8 FMAs in order;
// the four groups reduce in the original 16,8,4,2,1 order. No intermediate [8][32] unpack matrix.
#if defined(_MSC_VER)
#define TIDE_INLINE static __forceinline
#else
#define TIDE_INLINE static inline __attribute__((always_inline))
#endif

template<int C>
TIDE_INLINE __m256i tide_load(const uint8_t *payload, int g, const TideTables& lut, __m256i& extra) {
    if constexpr (C==7) {
        const __m256i pair=_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(payload+16*g)));
        return _mm256_i32gather_epi32(lut.e8p_nibble,pair,4);
    } else if constexpr (C==3) {
        // Dilate eight 2-bit fields to nibbles. Add the separate high bit via a 1 KiB bit-plane table.
        __m256i x=_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(payload+16*g)));
        x=_mm256_and_si256(_mm256_or_si256(x,_mm256_slli_epi32(x,8)),_mm256_set1_epi32(0x00ff00ff));
        x=_mm256_and_si256(_mm256_or_si256(x,_mm256_slli_epi32(x,4)),_mm256_set1_epi32(0x0f0f0f0f));
        x=_mm256_and_si256(_mm256_or_si256(x,_mm256_slli_epi32(x,2)),_mm256_set1_epi32(0x33333333));
        const __m256i high=_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(payload+64+g*8)));
        return _mm256_or_si256(x,_mm256_slli_epi32(_mm256_i32gather_epi32(lut.plane4,high,4),2));
    } else {
        if constexpr (C==5) extra=_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(payload+128+g*8)));
        return _mm256_loadu_si256((const __m256i*)(payload+32*g));
    }
}
template<int C,int J>
TIDE_INLINE __m256 tide_q(__m256i p,__m256i extra) {
    __m256i v=_mm256_and_si256(_mm256_srli_epi32(p,J*4),_mm256_set1_epi32(15));
    if constexpr (C==5) v=_mm256_or_si256(v,_mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(extra,J),_mm256_set1_epi32(1)),4));
    constexpr float center=C==7?8.0f:C==3?3.5f:C==4?7.5f:15.5f;
    return _mm256_sub_ps(_mm256_cvtepi32_ps(v),_mm256_set1_ps(center));
}

template<int C, int B, int J>
TIDE_INLINE void tide_step(__m256i p,__m256i extra,const float* const* in,int off,__m256 (&s)[B]){
    const __m256 q=tide_q<C,J>(p,extra);
    for(int t=0;t<B;++t)s[t]=_mm256_fmadd_ps(q,_mm256_load_ps(in[t]+off+32*J),s[t]);
    if constexpr (J<7)tide_step<C,B,J+1>(p,extra,in,off,s);
}
template<int C,int B>
static void tide_rows(const uint8_t* w,int r0,int r1,int nsb,const float* const* in,const float* div255,
                      const TideTables& lut,float* out,int stride,int origin) {
    constexpr int S=C==7?70:C==3?102:C==4?134:166;
    const size_t row_bytes=static_cast<size_t>(S)*nsb;
    for(int r=r0;r<r1;++r){
        __m256 acc[B][4]{};
        const auto* row=w+size_t(r)*row_bytes;
        for(int sb=0;sb<nsb;++sb){
            const uint8_t* b=row+size_t(sb)*S;
            const int h=int(b[0])|(int(b[1])<<8);
            const float D=_mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h)));
            for(int g=0;g<4;++g){
                __m256i extra=_mm256_setzero_si256();
                const __m256i p=tide_load<C>(b+6,g,lut,extra);
                __m256 s[B]{};
                tide_step<C,B,0>(p,extra,in,256*sb+8*g,s);
                const __m256 scale=_mm256_set1_ps(D*div255[b[2+g]]);
                for(int t=0;t<B;++t)acc[t][g]=_mm256_fmadd_ps(scale,s[t],acc[t][g]);
            }
        }
        for(int t=0;t<B;++t){
            const __m256 l=_mm256_add_ps(acc[t][0],acc[t][2]);
            const __m256 h=_mm256_add_ps(acc[t][1],acc[t][3]);
            const __m256 a=_mm256_add_ps(l,h);
            const __m128 b=_mm_add_ps(_mm256_castps256_ps128(a),_mm256_extractf128_ps(a,1));
            const __m128 c=_mm_add_ps(b,_mm_movehl_ps(b,b));
            out[size_t(t)*stride+r-origin]=_mm_cvtss_f32(_mm_add_ss(c,_mm_shuffle_ps(c,c,1)));
        }
    }
}
template<int C>
static void tide_dispatch(const uint8_t* w,int r0,int r1,int nsb,const float* const* in,int nt,
    const float* div255,const TideTables& lut,float* out,int stride,int origin) {
    while(nt>=4){tide_rows<C,4>(w,r0,r1,nsb,in,div255,lut,out,stride,origin);nt-=4;in+=4;out+=4*stride;}
    if(nt==3)tide_rows<C,3>(w,r0,r1,nsb,in,div255,lut,out,stride,origin);
    if(nt==2)tide_rows<C,2>(w,r0,r1,nsb,in,div255,lut,out,stride,origin);
    if(nt==1)tide_rows<C,1>(w,r0,r1,nsb,in,div255,lut,out,stride,origin);
}
#undef TIDE_INLINE
