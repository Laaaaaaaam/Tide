"""Enable explicitly tested 2–16 activation IQ4_XS paths, preserving unsupported formats and overrides."""
from pathlib import Path
import hashlib,sys,shutil
root=Path(sys.argv[1]).resolve()
src=root/'engine/src'
f=src/'kernels/cpu/native_expert.cpp';d=src/'quant/x86/dot_avx2.cpp';g=src/'program/generate.cpp'
expected={f:'730acd73aa636ed958dd00f4d96f77b43b74e64e468d9dc2c7d8aed8e633c340',
          d:'9d795df490cc1711d3a9e06ffe7efccb070547eb46d19d886a9341cd1fb04f33',
          g:'05e1cb4d7e26ee5d60a7d3122d38ffe4de03dad8a3ebc911b5fcbe9ac7980454'}
for path,pin in expected.items():
    if hashlib.sha256(path.read_bytes()).hexdigest()!=pin:raise ValueError('unexpected file: '+path.name)
def insert(s,prefix,data):
    if s.count(prefix)!=1:raise RuntimeError('unexpected anchor '+prefix)
    return s.replace(prefix,data+prefix)
dot=insert(d.read_text('utf8'),'void tide_q4k_run(',r'''#include "iq_dual.inl"
void tide_dual_run(const uint8_t* w, size_t stride, const void* a, const void* b, float* x, float* y, int rows) {
    tide_iq4_dual(w,stride,static_cast<const uint8_t*>(a),static_cast<const uint8_t*>(b),x,y,rows);
}
''')
n=insert(f.read_text('utf8'),'void tide_q4k_run(',r'''void tide_dual_run(const uint8_t* w, size_t stride, const void* a, const void* b, float* x, float* y, int rows);
''')
n=insert(n,'static bool tide_iq4_active()',r'''static bool tide_dual_ok() {
    static const bool active=[]{
        const char* x=std::getenv("TIDE_DUAL");
        return (!x || *x!='0') && !std::getenv("STRATA_NO_DOT_X4");
    }();
    return active;
}
''')
n=n.replace('single-token IQ4_XS AVX2','IQ4_XS AVX2')
n=insert(n,'    if (f.gu_type == 23 && nt==1',r'''    if (f.gu_type==23 && nt>=2 && nt<=16 && n==2048 && f.gu_row==136*8 && f.tail_off==0 &&
        tide_iq4_active() && tide_dual_ok()) {
        for (int c=r0; c<r1; c+=64) {
            const int nr=(std::min)(64,r1-c);
            float g[2][64],u[2][64];
            const auto* row=blob+size_t(c)*f.gu_row;
            for (int t=0; t<nt; t+=2) {
                const int count=(std::min)(2,nt-t);
                if(count==2) {
                    strata::quant::avx2::tide_dual_run(row,f.gu_row,act[t],act[t+1],g[0],g[1],nr);
                    strata::quant::avx2::tide_dual_run(row+f.up_off,f.gu_row,act[t],act[t+1],u[0],u[1],nr);
                } else {
                    strata::quant::avx2::tide_iq4_run(row,f.gu_row,act[t],g[0],nr,n);
                    strata::quant::avx2::tide_iq4_run(row+f.up_off,f.gu_row,act[t],u[0],nr,n);
                }
                for(int z=0; z<count; ++z)for (int j=0;j<nr;++j) {
                    const float gs=g[z][j]*sg,us=u[z][j]*su;
                    ff[t+z][c+j]=(gs/(1.f+std::exp(-gs)))*us;
                }
            }
        }
        return;
    }
''')
n=insert(n,'    if (f.d_type==12 && f.gu_type==23 && nt==1',r'''    if (f.d_type==12 && f.gu_type==23 && nt>=2 && nt<=16 && n==512 && f.d_row==144*2 &&
        f.tail_off==0 && tide_iq4_active() && tide_dual_ok()) {
        for(int c=r0;c<r1;c+=64){
            const int nr=(std::min)(64,r1-c);
            const auto* row=blob+f.down_off+size_t(c)*f.d_row;
            for(int t=0;t<nt;++t){
                strata::quant::avx2::tide_q4k_run(row,f.d_row,hq[t],out[t]+c,nr);
                if(sd!=1.0f) for(int j=c;j<c+nr;++j)out[t][j]*=sd;
            }
        }
        return;
    }
''')
v=g.read_text('utf8')
assert v.count('Sunday Tide 0.1.3 (')==1
shutil.copyfile(Path(__file__).resolve().parent.parent/'src/iq_dual.inl',d.parent/'iq_dual.inl')
for path,data in [(g,v.replace('Sunday Tide 0.1.3 (','Sunday Tide 0.1.4 (')),(d,dot),(f,n)]:
    path.write_text(data,encoding='utf8',newline='\n')
print('Tide 0.1.4: paired IQ4_XS; disable with TIDE_DUAL=0')
