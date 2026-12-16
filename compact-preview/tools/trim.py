"""Enable an optional Windows-only release of interior, read-only Q4S map pages once uploaded."""
from pathlib import Path
from hashlib import sha256
import sys,shutil
root=Path(sys.argv[1]).resolve()
src=root/'engine/src'
inc=root/'engine/include/strata/core'
g=src/'program/generate.cpp'
f=src/'core/expert_source.cpp'
if sha256(f.read_bytes()).hexdigest()!='77be02ab3fcb03f17c031df87245a44f577c010af8712dde91453b20ddccd16e':
    raise RuntimeError('expected unmodified upstream expert_source.cpp')
def patch(text,before,after):
    assert text.count(before)==1,before
    return text.replace(before,after)
def imported(path):
    h='#include "strata/core/expert_source.hpp"'
    return patch(path.read_text(encoding='utf-8'),h,h+'\n#include "strata/core/tide_trim.hpp"')
a,b=imported(g),imported(f)
a=patch(a,'rss_probe("before the release");','rss_probe("before the release");\n            strata::tide::StartupRelease tide_release_scope;')
a=patch(a,'Sunday Tide 0.1.0 (','Sunday Tide 0.1.1 (')
split='uint64_t Q4sExpertSource::release(int64_t layer, int64_t expert) {'
before,after=b.split(split)
after=patch(after,'    (void) p; (void) bytes;',r'''    // Only this expert's interior pages. A different expert can share its first/last partial page.
    // The source is MapViewOfFile(FILE_MAP_READ). This never writes to weights or trims other processes.
    if (!strata::tide::may_trim()) return 0;
    static const uint64_t page=[]{
        SYSTEM_INFO info{}; GetSystemInfo(&info); return uint64_t(info.dwPageSize);
    }();
    if (page==0) return 0;
    const uint64_t off=(page - uintptr_t(p)%page)%page;
    if (bytes<=off) return 0;
    const uint64_t n=(bytes-off)/page*page;
    if (!n) return 0;
    const DWORD saved=GetLastError();
    SetLastError(ERROR_SUCCESS);
    const BOOL ok=VirtualUnlock((LPVOID)(p+off),(SIZE_T)n);
    const DWORD reason=GetLastError();
    SetLastError(saved);
    // ERROR_NOT_LOCKED is the normal case for a read-only mapped span. This is advisory, not a guarantee.
    if (ok || reason==ERROR_NOT_LOCKED) return n;''')
shutil.copyfile(Path(__file__).resolve().parent.parent/'src/tide_trim.hpp',inc/'tide_trim.hpp')
g.write_text(a,encoding='utf-8',newline='\n')
f.write_text(before+split+after,encoding='utf-8',newline='\n')
print('Sunday Tide 0.1.1 Windows warm-start release enabled (TIDE_TRIM=0 disables).')
