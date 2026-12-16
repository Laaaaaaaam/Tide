"""0.1.7: issue SSD reads first, copy leased hits before waiting, report cumulative tier facts."""
from pathlib import Path
import hashlib,sys,shutil
engine=Path(sys.argv[1]).resolve()/'engine'
inc=engine/'include/strata/core'
f=engine/'src/core/expert_source.cpp'
g=engine/'src/program/generate.cpp'
h=inc/'expert_source.hpp'
pins={f:'d9a214da69ea76d32574d701ccd8abe7f96ae5f2af04f79e43f40183fb7eab3f',
      g:'ea1e24edcc907599282056234254fde681151898600199bb477535dda891ef11',
      h:'581077e485f53f693f5b688fb773aa5c04505935ab7dec882f5a32863443eaf7'}
for p,d in pins.items():
    if hashlib.sha256(p.read_bytes()).hexdigest()!=d:raise ValueError('unrecognized source '+p.name)
text={p:p.read_text('utf8') for p in pins}
def change(p,a,b):
    if text[p].count(a)!=1:raise ValueError('missing unique anchor '+repr(a))
    text[p]=text[p].replace(a,b)
change(h,'    bool read_uncached(const Fill* fills, size_t n) const;', '''    bool read_uncached(const Fill* fills, size_t n, void (*while_waiting)(void*)=nullptr,
                       void* waiting_context=nullptr) const;''')
anchor='    bool drop_mapping(std::string& why);'
change(h,anchor,anchor+'\n    bool tide_harbor_checkpoint() const;')
change(f,'''        return harbor_->read(true,fills,n,layer_blob_bytes_,[this](const Fill* batch,size_t count) {
            return read_uncached(batch,count);''','''        return harbor_->read_pipelined(true,fills,n,layer_blob_bytes_,
            [this](const Fill* batch,size_t count,void(*work)(void*),void* context) {
            return read_uncached(batch,count,work,context);''')
change(f,'bool FileExpertSource::read_uncached(const Fill* fills, size_t n) const {','''bool FileExpertSource::tide_harbor_checkpoint() const {
#if defined(_WIN32)
    if(harbor_){harbor_->checkpoint();return true;}
#endif
    return false;
}

bool FileExpertSource::read_uncached(const Fill* fills, size_t n, void (*while_waiting)(void*),void* waiting_context) const {
#if !defined(_WIN32)
    (void)while_waiting;(void)waiting_context;
#endif''')
anchor='    std::vector<DWORD>& got = sc.got;'
change(f,anchor,'''    // Disk requests are in flight. Finish independent memory hits before blocking.
    // The callback runs synchronously, never escapes this function and owns no CUDA state.
    if(issued && while_waiting)while_waiting(waiting_context);
'''+anchor)
anchor='                std::fprintf(stderr, "strata serve: expert tiers: GPU %lld hits this request; since the start RAM %lld blobs, files %lld blobs "'
change(g,anchor,'''                const bool tide_harbor=src.tide_harbor_checkpoint();
'''+anchor)
anchor='                             src.gguf_mode() ? " (the GGUF in place)" : "");'
change(g,anchor,'''                             tide_harbor ? " (logical file-tier demand including Harbor; not physical disk bytes)" :
                             src.gguf_mode() ? " (the GGUF in place)" : "");''')
change(g,'Sunday Tide 0.1.6 (','Sunday Tide 0.1.7 (')
shutil.copyfile(Path(__file__).resolve().parents[1]/'src/tide_harbor.hpp',inc/'tide_harbor.hpp')
for p,s in text.items():p.write_text(s,encoding='utf8',newline='\n')
print('Sunday Tide 0.1.7: Harbor issue/copy/wait pipeline and per-request accounting.')
