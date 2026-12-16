#include "gguf.hpp"
#include "delivery.hpp"
#include <cstdio>
using namespace tide;
int main(int argc,char** argv){
    try{
        if(argc==4&&string(argv[1])=="--layout"){
            GGUF src(argv[2]);bool next=string(argv[3])=="next";
            require(next||string(argv[3])=="body","unknown dense layout");
            DensePlan plan(src,next);
            printf("@ %llu %llu\n",plan.size,plan.payload);
            for(const auto& e:plan.entries)
                printf("T %s %llu %llu %llu\n",e.name->c_str(),e.tensor->offset,e.target,e.tensor->bytes);
            for(const auto& part:plan.ranges)
                printf("R %llu %llu %llu\n",part.source,part.target,part.bytes);
            return 0;
        }
        if(argc==2){GGUF tmp(argv[1]);printf("ok\n");return 0;}
        if(argc==3){
            GGUF source(argv[1]),table(argv[2]);
            Shape shape(source,table);
            for(const auto& k:source.tensors){
                const auto& t=k.second;
                printf("%s %d %llu %llu %llu %llu %llu\n",k.first.c_str(),t.type,t.cols,t.rows,t.planes,t.offset,t.bytes);
            }
            return 0;
        }
        string root="../iq4/";
        GGUF a(root+"trunk40-UD-IQ4_XS.gguf"),b(root+"ple.gguf"),c(root+"mtp-bf16/mtp-q8_0.gguf");
        Shape s(a,b);
        for(const GGUF* f:{&a,&b,&c})for(const auto& k:f->tensors){
            const auto& t=k.second;
            printf("%s %d %llu %llu %llu %llu %llu\n",k.first.c_str(),t.type,t.cols,t.rows,t.planes,t.offset,t.bytes);
        }
        for(auto idx:s.indices(99,1,7))printf("@ %llu\n",idx);
        return 0;
    }catch(const std::exception& e){fprintf(stderr,"%s\n",e.what());return 1;}
}