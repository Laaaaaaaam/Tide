// User asked for a better local engine. This file belongs to Sunday Tide, not stock Strata.
// The scope is thread local: a worker fetching an expert in parallel never inherits this flag.
#pragma once
#include <cstdlib>
namespace strata::tide {
inline thread_local bool in_startup_release=false;
struct StartupRelease {
    bool prior=in_startup_release;
    StartupRelease() noexcept { in_startup_release=true; }
    ~StartupRelease() noexcept { in_startup_release=prior; }
    StartupRelease(const StartupRelease&)=delete;
    StartupRelease& operator=(const StartupRelease&)=delete;
};
inline bool may_trim() {
    static const int mode=[]{
        const char *s=std::getenv("TIDE_TRIM");
        return !s ? 1 : *s=='2'?2:*s=='1'?1:0;
    }();
    return mode==2 || (mode==1 && in_startup_release);
}
}
