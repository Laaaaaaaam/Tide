"""Route only exact IQ4_XS -> Q4_K 512-wide rows to the Windows AVX2 DOWN kernel."""
from pathlib import Path
import hashlib,sys,shutil
root=Path(sys.argv[1]).resolve()
src=root/'engine/src'
f=src/'kernels/cpu/native_expert.cpp';d=src/'quant/x86/dot_avx2.cpp';g=src/'program/generate.cpp'
expected={f:'ef5ebdc1a4fb65eeafb74e739483435d0bab2833db0fa9981a33e4aacf946c51',
          d:'99b948762a1d01148aea2128dbbcf2337f62085845c4f52d990bd971e5360562',
          g:'1a0b32640959a92dfb8e2200872c18247f52e0ca8901d49d8dcf7cf58df32112'}
for path,pin in expected.items():
    if hashlib.sha256(path.read_bytes()).hexdigest()!=pin:raise ValueError('unexpected file: '+path.name)
def insert(s,prefix,data):
    assert s.count(prefix)==1,prefix
    return s.replace(prefix,data+prefix)
dot=insert(d.read_text('utf8'),'void tide_iq4_run(',r'''#include "tide_q4k.inl"
void tide_q4k_run(const uint8_t* w, size_t stride, const void* a, float* out, int rows) {
    tide_q4k_down(w,stride,static_cast<const uint8_t*>(a),out,rows);
}
''')
n=insert(f.read_text('utf8'),'void tide_iq4_run(',r'''void tide_q4k_run(const uint8_t* w, size_t stride, const void* a, float* out, int rows);
''')
n=insert(n,'    if (f.d_type==23 && nt==1 && n==512',r'''    if (f.d_type==12 && f.gu_type==23 && nt==1 && n==512 && f.d_row==144*2 && f.tail_off==0 && tide_iq4_active()) {
        strata::quant::avx2::tide_q4k_run(blob+f.down_off+size_t(r0)*f.d_row,f.d_row,hq[0],out[0]+r0,r1-r0);
        if(sd!=1.0f) for(int j=r0;j<r1;++j)out[0][j]*=sd;
        return;
    }
''')
v=g.read_text('utf8')
assert v.count('Sunday Tide 0.1.2 (')==1
shutil.copyfile(Path(__file__).resolve().parent.parent/'src/tide_q4k.inl',d.parent/'tide_q4k.inl')
for path,data in [(g,v.replace('Sunday Tide 0.1.2 (','Sunday Tide 0.1.3 (')),(d,dot),(f,n)]:
    path.write_text(data,encoding='utf8',newline='\n')
print('Tide 0.1.3: Q4_K DOWN AVX2 within the IQ4_XS path, unless TIDE_IQ4=0')
