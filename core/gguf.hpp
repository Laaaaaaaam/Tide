// Tide Core. Read-only GGUF v3 reader; no intermediate weight pack, plugins or side effects.
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <cstring>
#include <string>
#include <vector>
#include <map>
#include <stdexcept>
#include <cmath>
#include <memory>
#ifdef _WIN32
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <unistd.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#endif
namespace tide {
using Bytes=const unsigned char*;
using U64=std::uint64_t;
using U32=std::uint32_t;
using std::string;
static_assert(sizeof(void*)==8, "64 bit process required");
// Hot routing checks use literals. Avoid temporary strings for every expert.
inline void require(bool ok, const char* e){if(!ok)throw std::runtime_error(e);}
inline void require(bool ok, const string& e){ if(!ok)throw std::runtime_error(e); }
inline U64 mul(U64 a,U64 b) {
    require(!b||a<=UINT64_MAX/b,"tensor size overflow");return a*b;
}
inline U64 alignup(U64 n,U64 a) {
    require(a && !(a&(a-1)) && a<=65536 && n<=UINT64_MAX-(a-1),"bad alignment");
    return (n+a-1)&~(a-1);
}
struct View {
    Bytes data=nullptr; U64 size=0;
    View(const View&)=delete;
    View& operator=(const View&)=delete;
#ifdef _WIN32
    explicit View(const string& path){
        int n=MultiByteToWideChar(CP_UTF8,MB_ERR_INVALID_CHARS,path.c_str(),-1,nullptr,0);
        require(n>1,"path not UTF-8");
        std::wstring w(n,L'\0');
        require(MultiByteToWideChar(CP_UTF8,MB_ERR_INVALID_CHARS,path.c_str(),-1,&w[0],n)==n,"invalid path");
        HANDLE f=CreateFileW(w.c_str(),GENERIC_READ,FILE_SHARE_READ,nullptr,OPEN_EXISTING,
                             FILE_ATTRIBUTE_NORMAL|FILE_FLAG_RANDOM_ACCESS,nullptr);
        require(f!=INVALID_HANDLE_VALUE,"could not open model file");
        LARGE_INTEGER len{};
        bool ok=GetFileType(f)==FILE_TYPE_DISK && GetFileSizeEx(f,&len) && len.QuadPart>0;
        HANDLE m=ok?CreateFileMappingW(f,nullptr,PAGE_READONLY,0,0,nullptr):nullptr;
        CloseHandle(f);
        require(m!=nullptr,"could not map model file");
        data=static_cast<Bytes>(MapViewOfFile(m,FILE_MAP_READ,0,0,0));CloseHandle(m);
        require(data!=nullptr,"model mapping failed");size=len.QuadPart;
    }
    ~View(){if(data)UnmapViewOfFile(data);}
#else
    explicit View(const string& path) {
        int fd=open(path.c_str(),O_RDONLY|O_CLOEXEC);
        require(fd>=0,"could not open model file");
        struct stat st{};
        bool ok=fstat(fd,&st)==0 && S_ISREG(st.st_mode)&&st.st_size>0;
        void* p=ok?mmap(nullptr,st.st_size,PROT_READ,MAP_PRIVATE,fd,0):MAP_FAILED;
        close(fd);require(p!=MAP_FAILED,"could not map model file");
        data=static_cast<Bytes>(p);size=st.st_size;
        madvise(p,size,MADV_RANDOM);
    }
    ~View(){ if(data)munmap(const_cast<unsigned char*>(data),size); }
#endif
};
struct Cursor {
    Bytes p;U64 n,pos=0;
    Bytes take(U64 k) {
        if(k>n-pos)throw std::runtime_error("truncated GGUF");
        Bytes r=p+pos;pos+=k;return r;
    }
    template<class T> T get(){ T x;std::memcpy(&x,take(sizeof(T)),sizeof(T));return x; }
    string text(U64 limit=1024){
        U64 len=get<U64>();require(len<=limit,"GGUF label too long");
        return string(reinterpret_cast<const char*>(take(len)),size_t(len));
    }
    U64 integer(U32 ty) {
        switch(ty){
        case 0:case 7:return get<std::uint8_t>();
        case 1:return get<std::int8_t>();
        case 2:return get<std::uint16_t>();
        case 3:return get<std::int16_t>();
        case 4:return get<U32>();
        case 5:return get<std::int32_t>();
        case 10:return get<U64>();
        case 11:return get<std::int64_t>();
        default:throw std::runtime_error("not integer");
        }
    }
};
inline int chunk(int t){
    switch(t){
    case 0:case 1:case 30:return 1;
    case 8:case 20:return 32;
    case 12:case 13:case 14:case 23:return 256;
    default:throw std::runtime_error("unsupported weight type "+std::to_string(t));
    }
}
inline U64 row_bytes(int t,U64 width){
    int c=chunk(t);require(width>0&&width%c==0,"invalid quantized row");
    int b=(t==0?4:(t==1||t==30)?2:t==8?34:t==20?18:t==12?144:t==13?176:t==14?210:136);
    return mul(width/c,b);
}
struct Tensor {
    int type=-1;int rank=0; U64 cols=1,rows=1,planes=1,offset=0,bytes=0;Bytes data=nullptr;
    U64 stride()const{return bytes/planes;}
};
struct GGUF {
    View view;
    std::map<string,Tensor> tensors;
    std::map<string,std::vector<U64>> meta;
    std::map<string,double> real;
    std::map<string,string> labels;
    U64 start=0;
    bool joined=false;
    void separate(const string& key,const string& lower,const string& upper,
                  U64 cols,U64 r0,U64 r1){
        const Tensor original=at(key,cols,r0+r1);
        require(original.rank==2&&original.planes==1,"joined tensor rank");
        Tensor a=original,b=original;
        U64 stride=row_bytes(original.type,cols);
        a.rows=r0;a.bytes=mul(r0,stride);
        b.rows=r1;b.bytes=mul(r1,stride);b.offset+=a.bytes;b.data+=a.bytes;
        require(a.bytes+b.bytes==original.bytes,"joined tensor size");
        tensors.erase(key);
        require(tensors.emplace(lower,a).second&&tensors.emplace(upper,b).second,"shadowed tensor");
    }
    void canonicalize(){
        auto arch=labels.find("general.architecture");
        if(arch==labels.end()||arch->second!="qwen4exp"||!meta.count("qwen4exp.block_count")
            ||number("qwen4exp.block_count")!=41||tensors.size()==1)return;
        require(tensors.size()==911&&number("qwen4exp.nextn_predict_layers")==1,"unsupported joined model");
        require(list("qwen4exp.attention.recurrent_layers",41)[40]==0&&
                list("qwen4exp.attention.compress_ratios",41)[40]==4,"invalid next-token predictor");
        for(int i=0;i<41;++i){
            string b="blk."+std::to_string(i)+".";
            for(auto style:{"hc_attn_","hc_ffn_"}){
                string base=b+style;
                separate(base+"down_inject.weight",base+"down.weight",base+"inject.weight",8192,256,4);
            }
            if(i!=40&&i%4!=3){
                separate(b+"ssm_beta_alpha.weight",b+"ssm_beta.weight",b+"ssm_alpha.weight",2048,32,32);
                separate(b+"attn_qkv_gate.weight",b+"attn_qkv.weight",b+"attn_gate.weight",2048,8192,4096);
            }
        }
        joined=true;
    }
    explicit GGUF(const string& path):view(path) {
        constexpr U64 header_budget=U64(128)<<20;
        Cursor in{view.data,std::min(header_budget,view.size)};
        require(in.get<U32>()==0x46554747U && in.get<U32>()==3,"GGUF v3 required");
        U64 nt=in.get<U64>(),nk=in.get<U64>();require(nt&&nt<=8192&&nk<=8192,"GGUF count");
        for(U64 i=0;i<nk;++i){
            string key=in.text(512);U32 t=in.get<U32>();
            require(meta.emplace(key,std::vector<U64>{}).second,"duplicate metadata key");
            U64 count=1;
            bool array=t==9;
            if(array){t=in.get<U32>();count=in.get<U64>();}
            require(t<=12&&t!=9&&count<=2000000,"invalid GGUF value");
            if(t==8){
                if(!array&&(key=="general.architecture"||key=="general.name"))labels[key]=in.text(65536);
                else for(U64 j=0;j<count;++j)in.take(in.get<U64>());
            } else if(t==6||t==12){
                if(!array)real[key]=(t==6?double(in.get<float>()):in.get<double>());
                else in.take(mul(count,t==6?4:8));
            } else {
                auto& v=meta.at(key);
                if(count<=128){
                    v.reserve(size_t(count));
                    for(U64 j=0;j<count;++j)v.emplace_back(in.integer(t));
                }else{
                    static constexpr int sizes[]={1,1,2,2,4,4,4,1,0,0,8,8,8};
                    in.take(mul(count,sizes[t]));
                }
            }
        }
        U64 alignment=meta.count("general.alignment") ? number("general.alignment") : 32;
        require(alignment>=16,"GGUF alignment too small");
        for(U64 i=0;i<nt;++i){
            string name=in.text(512); Tensor a;
            require(!name.empty()&&name.find('\0')==string::npos,"invalid tensor name");
            a.rank=int(in.get<U32>());
            require(a.rank>=1&&a.rank<=3,"invalid GGUF rank");
            a.cols=in.get<U64>(); if(a.rank>1)a.rows=in.get<U64>(); if(a.rank>2)a.planes=in.get<U64>();
            require(a.rows&&a.planes&&a.cols<=INT32_MAX&&a.rows<=INT32_MAX&&a.planes<=65536,"tensor shape");
            a.type=int(in.get<U32>());a.offset=in.get<U64>();
            require(a.offset%alignment==0,"unaligned tensor");
            a.bytes=mul(row_bytes(a.type,a.cols),mul(a.rows,a.planes));
            require(tensors.emplace(name,a).second,"duplicate tensor");
        }
        start=alignup(in.pos,alignment);require(start<=view.size,"missing tensor region");
        std::vector<std::pair<U64,U64>> intervals;
        for(auto& kv:tensors){
            auto& a=kv.second;
            require(a.offset<=view.size-start&&a.bytes<=view.size-start-a.offset,"tensor overrun: "+kv.first);
            a.offset+=start;a.data=view.data+a.offset;
            intervals.emplace_back(a.offset,a.offset+a.bytes);
        }
        std::sort(intervals.begin(),intervals.end());
        for(size_t i=1;i<intervals.size();++i)
            require(intervals[i-1].second<=intervals[i].first,"overlapping tensors");
        canonicalize();
    }
    const Tensor& at(const string& key,U64 c,U64 r=1,U64 p=1,int type=-1)const{
        auto it=tensors.find(key);require(it!=tensors.end(),"missing "+key);
        const auto& a=it->second;
        require(a.cols==c&&a.rows==r&&a.planes==p&&(type<0||a.type==type),"shape or precision mismatch: "+key);
        return a;
    }
    const std::vector<U64>& list(const string& key,size_t n)const{
        auto it=meta.find(key);require(it!=meta.end()&&it->second.size()==n,"metadata mismatch: "+key);
        return it->second;
    }
    U64 number(const string& key)const{return list(key,1)[0];}
};
struct Shape {
    std::array<U64,3> multipliers;
    std::array<U64,16> offsets,moduli;
    int boundary;
    Shape(const GGUF& g,const GGUF& p){
        require(g.number("qwen4exp.block_count")==U64(g.joined?41:40),"trunk length");
        auto a=g.labels.find("general.architecture");
        require(a!=g.labels.end()&&a->second=="qwen4exp","not Qwen4Exp");
        static const std::pair<const char*,U64> expected[]={
            {"embedding_length",2048},{"expert_used_count",8},{"expert_count",256},
            {"attention.head_count",16},{"attention.head_count_kv",2},{"attention.key_length",256},
            {"attention.value_length",256},{"rope.dimension_count",64},{"ssm.state_size",128},
            {"ssm.conv_kernel",4},{"ssm.group_count",16},{"ssm.time_step_rank",32},{"ssm.inner_size",4096},
            {"hyper_connection.count",4},{"hyper_connection.low_rank",256},{"expert_feed_forward_length",512},
            {"expert_shared_feed_forward_length",512},{"full_attention_interval",4},{"attention.indexer.top_k",2048},
            {"attention.indexer.key_length",128},{"attention.indexer.head_count",4},
            {"ple.heads_per_ngram",8},{"ple.ngram_size",3},{"ple.conv_kernel",4},{"ple.layers",1},
            {"embedding_length_per_layer_input",128},{"ple.eos_token_id",248044}
        };
        for(auto kv:expected){string key="qwen4exp."+string(kv.first);
            require(g.number(key)==kv.second,"unsupported model shape: "+key);}
        require(g.real.at("qwen4exp.rope.freq_base")==1e7&&
            std::abs(g.real.at("qwen4exp.attention.layer_norm_rms_epsilon")-1e-6)<1e-12,"numeric constants");
        for(int i=0;i<40;++i){
            require(g.list("qwen4exp.attention.recurrent_layers",g.joined?41:40)[i]==U64(i%4!=3),"recurrent mask");
            require(g.list("qwen4exp.attention.compress_ratios",g.joined?41:40)[i]==U64(i%4==3?4:0),"index pool ratio");
        }
        boundary=int(g.number("qwen4exp.ple.eos_token_id"));
        const auto& rows=p.at("per_layer_token_embd.weight",128,160003584,1,20);
        std::copy_n(g.list("qwen4exp.ple.layer_multipliers",3).begin(),3,multipliers.begin());
        std::copy_n(g.list("qwen4exp.ple.head_offsets",16).begin(),16,offsets.begin());
        std::copy_n(g.list("qwen4exp.ple.head_vocab_sizes",16).begin(),16,moduli.begin());
        for(int i=0;i<16;++i)require(moduli[i]&&offsets[i]<rows.rows&&moduli[i]<=rows.rows-offsets[i],"PLE table bounds");
    }
    std::array<U64,16> indices(int id,int prev,int before)const{
        if(prev<0||prev==boundary)prev=before=boundary;
        if(before<0)before=boundary;
        U64 h=U64(id)*multipliers[0] ^ U64(prev)*multipliers[1];
        std::array<U64,16> out{};
        for(int i=0;i<16;++i){
            if(i==8)h^=U64(before)*multipliers[2];
            out[i]=offsets[i]+h%moduli[i];
        }
        return out;
    }
};
} // namespace tide
