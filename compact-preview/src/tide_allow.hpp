// Optional request-local allowlist for extraction and finite-alphabet tasks.
// The full model still ranks all admitted tokens. No token ID gets a positive bias.
#pragma once
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>
namespace strata::tide {
inline bool allow_tokens(const std::string& text, int vocab, std::vector<float>& output, std::string& error) {
    output.clear();
    error.clear();
    // Bound input even for a caller using the native line protocol directly.
    if (vocab<=0 || vocab>(1<<24) || text.empty() || text.size()>32768) {
        error="invalid token list length or vocabulary";
        return false;
    }
    std::vector<float> mask(size_t(vocab),-std::numeric_limits<float>::infinity());
    unsigned id=0, digits=0, count=0;
    for(size_t i=0;i<=text.size();++i){
        const char ch=i<text.size()?text[i]:',';
        if(ch==','){
            if(digits==0 || ++count>4096){error="empty or oversized list";return false;}
            if(mask[id]==0.f){error="duplicate token";return false;}
            mask[id]=0.f;id=0;digits=0;
        }else if(ch>='0' && ch<='9'){
            if(++digits>9){error="token ID is too long";return false;}
            id=id*10u+unsigned(ch-'0');
            if(id>=unsigned(vocab)){error="token ID outside vocabulary";return false;}
        }else{
            error="expected token IDs separated by commas";return false;
        }
    }
    output.swap(mask);
    return true;
}
} // namespace strata::tide
