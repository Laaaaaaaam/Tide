"""Pin and apply the standalone engine patch without shell-generated commands."""
from pathlib import Path
import os,sys,shutil,hashlib
here=Path(__file__).resolve().parent
root=Path(sys.argv[1]).resolve()
kern=root/'engine/src/kernels/cpu'
assert (root/'LICENSE').read_text('utf-8')==(here.parent/'STRATA-LICENSE.txt').read_text('utf-8')
files=['q4s_cpu_kern.hpp','q4s_avx2.cpp','q4s_cpu.cpp']
pins=['5a95b7f2a9ddce372515141c59856c258ae39bb33c755fe1c6c2527053de3884','a0b699db2d46b2f89b9697f84a442ce7e4cafeabdade834a6f69b02173dad8ac','9a2e64bf36848dafc7d25f8517279ee75966abf28eca01c4e425264e2777c1a3']
if [hashlib.sha256((kern/name).read_bytes()).hexdigest() for name in files]!=pins:
    raise RuntimeError('Need a clean Niko1221/Strata archive, bda530469671')
orig={name:(kern/name).read_text('utf-8') for name in files}
def change(name,before,after):
    assert orig[name].count(before)==1,(name,before)
    orig[name]=orig[name].replace(before,after)
change(files[0],'#include <cstdint>','#include <cstdint>\n#include "tide_tables.hpp"')
change(files[0],'int out_row_base);','int out_row_base, const TideTables* tide = nullptr);')
change(files[1],'#include "q4s_unpack.inl"','#include "q4s_unpack.inl"\n#include "tide_rows.inl"')
change(files[1],'int out_row_base) {','''int out_row_base, const TideTables* tide) {
    if (tide != nullptr) {
        switch (code) {
#define TIDE_CASE(C) case C: tide_dispatch<C>(wbase,r0,r1,nsb,x_t_ptrs,nt,tab.div255,*tide,out_base,out_stride,out_row_base); return
            TIDE_CASE(3); TIDE_CASE(4); TIDE_CASE(5); TIDE_CASE(7);
#undef TIDE_CASE
            default: break;
        }
    }''')
change(files[2],'    if (isa == 2) {\n        q4s::avx2_dot_rows','''    if (isa == 2) {
        // One immutable table per process. No pointer-identity cache for request-local activations.
        static q4s::TideTables tide{};
        static const bool enabled = [] {
            const char* mode = std::getenv("TIDE_AVX2");
            const bool on = (mode==nullptr || mode[0]!='0') && tide.build(strata::q4lite::cpu::e8p_table());
            std::fprintf(stderr,"Sunday Tide: Q4S direct AVX2 %s (3,4,5,7; unchanged precision)\\\\n", on ? "on" : "off");
            return on;
        }();
        q4s::avx2_dot_rows'''.replace('\\\\n','\\n'))
change(files[2],'q4s_tables(), strata::q4lite::cpu::e8p_table(), out_base, out_stride, out_row_base);','q4s_tables(), strata::q4lite::cpu::e8p_table(), out_base, out_stride, out_row_base, enabled ? &tide : nullptr);')
if len(sys.argv)==2:
    f=root/'engine/src/program/generate.cpp'
    expected="b20a66553d2a8c4b48b4cb9a83440da3b8319e356bb738dc3099ff965bbacba7"
    if hashlib.sha256(f.read_bytes()).hexdigest()!=expected:raise RuntimeError('wrong upstream version')
    code=f.read_text('utf-8')
    original=r'std::printf("strata %s\n", STRATA_VERSION);'
    replacement=r'std::printf("Sunday Tide 0.1.0 (Strata %s base; Qwen4 / CUDA sm_89 / AVX2)\n", STRATA_VERSION);'
    assert code.count(original)==1
    f.write_text(code.replace(original,replacement),encoding='utf-8',newline='\n')
if len(sys.argv)>2:
    kern=Path(sys.argv[2]).resolve();kern.mkdir(exist_ok=True,parents=True)
    shutil.copyfile(root/'engine/src/kernels/cpu/q4s_unpack.inl',kern/'q4s_unpack.inl')
for name in files:
    (kern/name).write_text(orig[name],encoding='utf-8',newline='\n')
for k in ('tide_rows.inl','tide_tables.hpp'):shutil.copyfile(here.parent/'src'/k,kern/k)
print('Sunday Tide kernel installed in',kern)
