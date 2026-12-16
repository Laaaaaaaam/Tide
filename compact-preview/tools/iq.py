"""Add a Windows AVX2-only single-token IQ4_XS expert path. Leave plain scalar and AVX-512 fallbacks intact."""
from pathlib import Path
import hashlib,sys,shutil
root=Path(sys.argv[1]).resolve()
src=root/'engine/src'
f=src/'kernels/cpu/native_expert.cpp';d=src/'quant/x86/dot_avx2.cpp';g=src/'program/generate.cpp'
expected={f:'47f7007445cf9b8347acf3b2c21b6dc8704599224a4a1312811ab87e6596ff23',d:'770220492a2476af0c8cdd8e738f55c83dc9c30b18b0506278f13553c406f30b'}
for path,pin in expected.items():
    if hashlib.sha256(path.read_bytes()).hexdigest()!=pin:raise ValueError('unexpected upstream file: '+path.name)
def insert(s,prefix,data):
    assert s.count(prefix)==1,prefix
    return s.replace(prefix,data+prefix)
dot=insert(d.read_text('utf8'),'void dot_q8_0_q8_0_opt(',r'''#include "tide_iq4.inl"
void tide_iq4_run(const uint8_t* w, size_t stride, const void* a, float* out, int rows, int n) {
    if (n == 2048) tide_iq4_rows<8>(w,stride,static_cast<const uint8_t*>(a),out,rows);
    else if (n == 512) tide_iq4_rows<2>(w,stride,static_cast<const uint8_t*>(a),out,rows);
}

''')
defs=r'''#if defined(_WIN32) && defined(_M_X64) && defined(STRATA_OWN_CPU_QUANT)
#define TIDE_IQ4_WIN 1
namespace strata::quant::avx2 {
void tide_iq4_run(const uint8_t* w, size_t stride, const void* a, float* out, int rows, int n);
}
#endif

'''
n=insert(f.read_text('utf8'),'namespace strata::kernels::cpu {',defs)
n=insert(n,'template <NativeArithmetic Arithmetic>\nvoid native_gu_rows_impl',r'''#if defined(TIDE_IQ4_WIN)
static bool tide_iq4_active() {
    static const bool active=[]{
        const char* opt=std::getenv("TIDE_IQ4");
        const bool enabled=(!opt || opt[0]!='0') && !std::getenv("STRATA_NO_IQ256") &&
            !std::getenv("STRATA_DOT_X4") && cpu_avx2_ok() && !cpu_avx512_ok() && flavour_avx2();
        std::fprintf(stderr,"Sunday Tide: single-token IQ4_XS AVX2 %s\n",enabled?"on":"off");
        return enabled;
    }();
    return active;
}
#endif

''')
n=insert(n,'    const Tr dot = traits(f.gu_type);',r'''#if defined(TIDE_IQ4_WIN)
    if (f.gu_type == 23 && nt==1 && n==2048 && f.gu_row==136*8 && f.tail_off==0 && tide_iq4_active()) {
        for (int c=r0; c<r1; c+=64) {
            const int nr=(std::min)(64,r1-c);
            float g[64],u[64];
            const auto* row=blob+size_t(c)*f.gu_row;
            strata::quant::avx2::tide_iq4_run(row,f.gu_row,act[0],g,nr,n);
            strata::quant::avx2::tide_iq4_run(row+f.up_off,f.gu_row,act[0],u,nr,n);
            for (int j=0;j<nr;++j) {
                const float gs=g[j]*sg,us=u[j]*su;
                ff[0][c+j]=(gs/(1.f+std::exp(-gs)))*us;
            }
        }
        return;
    }
#endif
''')
n=insert(n,'    const Tr dot = traits(f.d_type);',r'''#if defined(TIDE_IQ4_WIN)
    if (f.d_type==23 && nt==1 && n==512 && f.d_row==136*2 && f.tail_off==0 && tide_iq4_active()) {
        strata::quant::avx2::tide_iq4_run(blob+f.down_off+size_t(r0)*f.d_row,f.d_row,hq[0],out[0]+r0,r1-r0,n);
        if(sd!=1.0f) for(int j=r0;j<r1;++j)out[0][j]*=sd;
        return;
    }
#endif
''')
v=g.read_text('utf8')
assert v.count('Sunday Tide 0.1.1 (')==1
shutil.copyfile(Path(__file__).resolve().parent.parent/'src/tide_iq4.inl',d.parent/'tide_iq4.inl')
for path,data in [(g,v.replace('Sunday Tide 0.1.1 (','Sunday Tide 0.1.2 (')),(d,dot),(f,n)]:
    path.write_text(data,encoding='utf8',newline='\n')
print('Tide 0.1.2: IQ4_XS AVX2 activated unless disabled by TIDE_IQ4=0')
