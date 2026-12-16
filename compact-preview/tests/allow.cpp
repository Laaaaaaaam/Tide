#include "tide_allow.hpp"
#include "strata/core/logit_bias.hpp"
#include <cstdio>
#include <random>
#include <iostream>
int main(){
    std::mt19937 rng(45017451);
    std::vector<float> a,b;
    std::string e;
    for(int t=0;t<256;++t){
        int n=9+int(rng()%500);
        std::string allow,deny;
        for(int i=0;i<n;++i){
            const bool selected=i==0 || (i!=n-1 && (rng()%2)==0);
            if(selected){if(!allow.empty())allow+=',';allow+=std::to_string(i);}
            else {if(!deny.empty())deny+=',';deny+=std::to_string(i)+":-100";}
        }
        if(!strata::tide::allow_tokens(allow,n,a,e) || !strata::core::parse_logit_bias(deny,n,b,e) || a!=b)return 1;
    }
    for(auto v:{"", ",1","0,-1","1,","2,2","1,01","2.1","1,,2","128"," 2","1:20","42949672970123","0a1"}){
        if(strata::tide::allow_tokens(v,128,a,e) || !a.empty() || e.empty())return 2;
    }
    if(strata::tide::allow_tokens("3",0,a,e) || !a.empty() || e.empty())return 3;
    std::string s="0";
    for(int i=1;i<=4096;++i)s+=","+std::to_string(i);
    if(strata::tide::allow_tokens(s,8192,a,e) || !a.empty())return 4;
    if(!strata::tide::allow_tokens("15,16,17,18,19,20,21,22,23,24",248320,a,e))return 5;
    for(int i=0;i<248320;++i){
        const bool permitted=i>=15 && i<=24;
        if(permitted ? (a[i]!=0.f) : (!(std::isinf(a[i]) && a[i]<0)))return 6;
    }
    puts("PASS allowlist: 256 exact randomized inverse masks; 15 invalid lists; 248320-entry ten-digit mask");
    return 0;
}
