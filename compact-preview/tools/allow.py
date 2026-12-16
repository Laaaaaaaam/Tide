"""Add the optional 'allow_tokens=17,18,...' wire key. No more than 4,096 IDs."""
from pathlib import Path
import hashlib,sys,shutil
root=Path(sys.argv[1]).resolve()
g=root/'engine/src/program/generate.cpp'
if hashlib.sha256(g.read_bytes()).hexdigest()!='ead31327321830966900f12a19225a8087eb923ba71d26c9792e362413233b20':
    raise ValueError('unexpected program source')
s=g.read_text('utf8')
def change(before,after):
    global s
    if s.count(before)!=1:raise ValueError('unexpected anchor '+before)
    s=s.replace(before,after)
change('#include "strata/core/logit_bias.hpp"','#include "strata/core/logit_bias.hpp"\n#include "tide_allow.hpp"')
change('bool req_bias_present = false;',r'''bool req_bias_present = false;
            bool req_allow_present = false, req_allow_repeat = false;
            std::string req_allow_text;''')
change('else if (key == "pen_from")',r'''else if (key == "allow_tokens") {
                        req_allow_repeat |= req_allow_present;
                        req_allow_present = true;
                        req_allow_text = tok.substr(eq + 1);
                    }
                    else if (key == "pen_from")''')
old='            if (req_bias_present && !strata::core::parse_logit_bias('
change(old,r'''            if (req_allow_present) {
                if(req_bias_present || req_allow_repeat) {
                    std::printf("ERR allow_tokens: supply one allowlist and no logit_bias\n");
                    continue;
                }
                if(!strata::tide::allow_tokens(req_allow_text,(int)n_vocab,req_bias,bias_error)){
                    std::printf("ERR allow_tokens: %s\n",bias_error.c_str());
                    continue;
                }
            }
'''+old)
change('Sunday Tide 0.1.4 (','Sunday Tide 0.1.5 (')
shutil.copyfile(Path(__file__).resolve().parent.parent/'src/tide_allow.hpp',g.parent/'tide_allow.hpp')
g.write_text(s,encoding='utf8',newline='\n')
print('Tide 0.1.5: optional request-local allow_tokens; native logit path, unchanged behavior by default')
