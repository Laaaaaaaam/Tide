// Pair activations that selected the same expert. Decode each IQ4_XS nibble
// and its scale once for both, then restore stock lane order before the FP step.
#define TIDE_IQ4_DUAL_EMBEDDED 1
#if defined(_MSC_VER)
#define TIDE_DUAL_FORCE static __forceinline
#else
#define TIDE_DUAL_FORCE static inline __attribute__((always_inline))
#endif
TIDE_DUAL_FORCE __m256i tide_iq4_dual_join(__m256i lo, __m256i hi) {
    return _mm256_add_epi32(_mm256_permute2x128_si256(lo,hi,0x20),
                            _mm256_permute2x128_si256(lo,hi,0x31));
}
template<int K>
TIDE_DUAL_FORCE void tide_iq4_dual_acc(const uint8_t* b, const __m256i* u, const __m256i* v, __m256i scs, __m256i book,
                                        __m256i& p, __m256i& q, __m256i& r, __m256i& s){
    constexpr int base=4*K;
    const auto perm=_mm256_set_m128i(_mm_set1_epi16(short(0x0302+0x0101*base)),_mm_set1_epi16(short(0x0100+0x0101*base)));
    const auto sc=_mm256_shuffle_epi8(scs,perm);
    const auto raw=d2_::ld256(b+8+32*K);
    const auto m4=_mm256_set1_epi8(15);
    const auto lo=_mm256_shuffle_epi8(book,_mm256_and_si256(raw,m4));
    const auto alo=_mm256_abs_epi8(lo);
    p=_mm256_add_epi32(p,d2_::madd_group(alo,_mm256_sign_epi8(u[2*K],lo),sc));
    r=_mm256_add_epi32(r,d2_::madd_group(alo,_mm256_sign_epi8(v[2*K],lo),sc));
    const auto hi=_mm256_shuffle_epi8(book,_mm256_and_si256(_mm256_srli_epi16(raw,4),m4));
    const auto ahi=_mm256_abs_epi8(hi);
    q=_mm256_add_epi32(q,d2_::madd_group(ahi,_mm256_sign_epi8(u[2*K+1],hi),sc));
    s=_mm256_add_epi32(s,d2_::madd_group(ahi,_mm256_sign_epi8(v[2*K+1],hi),sc));
    if constexpr(K<3)tide_iq4_dual_acc<K+1>(b,u,v,scs,book,p,q,r,s);
}
static void tide_iq4_dual(const uint8_t* w,size_t stride,const uint8_t* a0,const uint8_t* a1,
                          float* out0,float* out1,int rows){
    TideIQ4Act x,y;
    tide_iq4_prepare(a0,8,x);tide_iq4_prepare(a1,8,y);
    const auto book=_mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)kvalues_iq4nl));
    for(int j=0;j<rows;++j){
        if(j+2<rows)d2_::prefetch2(w+stride*(j+2));
        __m256 totx=_mm256_setzero_ps(),toty=totx;
        for(int k=0;k<8;++k){
            const auto* b=w+size_t(j)*stride+136*k;
            const auto scales=_mm256_broadcastsi128_si256(d2_::iq4_xs_scales(b));
            __m256i p=_mm256_setzero_si256(),q=p,r=p,s=p;
            tide_iq4_dual_acc<0>(b,x.v[k],y.v[k],scales,book,p,q,r,s);
            const float d=h2f(d2_::ld16(b));
            totx=d2_::acc_step(totx,d*x.scale[k],tide_iq4_dual_join(p,q));
            toty=d2_::acc_step(toty,d*y.scale[k],tide_iq4_dual_join(r,s));
        }
        out0[j]=d2_::tree8(totx);out1[j]=d2_::tree8(toty);
    }
}
#undef TIDE_DUAL_FORCE
