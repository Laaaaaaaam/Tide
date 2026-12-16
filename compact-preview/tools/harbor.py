"""Add a decode-only read-through tier to the Windows file backend."""
from pathlib import Path
import hashlib,sys,shutil
engine=Path(sys.argv[1]).resolve()/'engine'
inc=engine/'include/strata/core'
f=engine/'src/core/expert_source.cpp'
g=engine/'src/program/generate.cpp'
h=inc/'expert_source.hpp'
pins={f:'55e3a54faaf196e80d093a05c8b8d04c473f6d16ba9c72bf8a2ce2f943876472',
      g:'1732e77201978e5b0c449d44f62b7663a058e8935aea1d28526e9c41d8f07274',
      h:'5218e5a43c6079b38fd5952424be0b3d8806f0ca040e62df994e86cb78377823'}
for p,d in pins.items():
    if hashlib.sha256(p.read_bytes()).hexdigest()!=d:raise ValueError('unrecognized source: '+p.name)
text={p:p.read_text('utf8') for p in pins}
def change(p,a,b):
    if text[p].count(a)!=1:raise ValueError('missing unique anchor '+repr(a))
    text[p]=text[p].replace(a,b)
change(h,'#pragma once','#pragma once\nnamespace strata::tide { class Harbor; }')
decl='    bool read_direct(const Fill* fills, size_t n) const;'
change(h,decl,decl+'''
    bool read_uncached(const Fill* fills, size_t n) const;
#if defined(_WIN32)
    std::shared_ptr<strata::tide::Harbor> harbor_;
#endif''')
anchor='#include <windows.h>'
change(f,anchor,anchor+'\n#include "strata/core/tide_harbor.hpp"')
change(f,'    io_stop();\n    inputs_.clear();','''    io_stop();
#if defined(_WIN32)
    harbor_.reset(); // end all tier activity before releasing immutable source handles
#endif
    inputs_.clear();''')
anchor='        direct_.push_back(h);\n    }'
change(f,anchor,anchor+'''
    if (!harbor_) harbor_=strata::tide::Harbor::open(n_layers_,n_expert_);''')
anchor='bool FileExpertSource::read_direct(const Fill* fills, size_t n) const {'
change(f,anchor,anchor+'''
#if defined(_WIN32)
    if (harbor_ && tl_decode) {
        return harbor_->read(true,fills,n,layer_blob_bytes_,[this](const Fill* batch,size_t count) {
            return read_uncached(batch,count);
        });
    }
#endif
    return read_uncached(fills,n);
}

bool FileExpertSource::read_uncached(const Fill* fills, size_t n) const {''')
change(f,"        // fill) on up to 4 threads, a decode layer's few misses on this one\n        std::atomic<size_t> next{0};\n        auto work = [&] {","        // fill) on up to 4 threads, a decode layer's few misses on this one\n        std::atomic<size_t> next{0};\n        const bool tide_decode=tl_decode;\n        auto work = [&,tide_decode] {\n            DecodeScope tide_scope;\n            tl_decode=tide_decode; // large batches on helper threads inherit the caller's phase")
change(g,'Sunday Tide 0.1.5 (','Sunday Tide 0.1.6 (')
shutil.copyfile(Path(__file__).resolve().parents[1]/'src/tide_harbor.hpp',inc/'tide_harbor.hpp')
for p,s in text.items():p.write_text(s,encoding='utf8',newline='\n')
print('Sunday Tide 0.1.6: optional Harbor second-level cache on Windows unbuffered decode reads.')
