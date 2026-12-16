#pragma once
#include "wave.cuh"
using namespace tide;
// Eight width positions, each run with and without combined kernels.
// No model, external data, live routes or device state from prior calls.
TIDE_EXPORT int residual_check(int kind,Bytes packed,int bytes,const float* input,int words,
                               float* out,int values,U64* counts){
    try{
        constexpr int Per=4*H+2*D+4,Total=Width*(Width+1)/2*Per;
        constexpr int Inputs=H+Width*(H+D+4+R+K*D+D+1+4);
        require(kind==0||kind==8||kind==13||kind==14||kind==30,"unknown residual weight");
        // The real trunk pairs a Q8_0 reduction/injection with Q6_K restoration.
        int region=int(H*row_bytes(kind,R));
        int expected_bytes=region+(kind==14?int(R*row_bytes(8,H)):0);
        require(packed&&bytes==expected_bytes&&input&&words==Inputs&&out&&values==Total&&counts,"residual fixture");
        Queue q;
        Storage<Byte> w(bytes);
        Storage<float> loaded(words),gold(Total),candidate(Total),mask(H*Width),moe(D*Width);
        Storage<Route> choices(Width);
        std::array<Route,Width> ranks{};
        for(int row=0;row<Width;++row)for(int j=0;j<K;++j){
            int key=(j+row)%K;
            ranks[row].id[j]=key;ranks[row].coeff[j]=float(key+1)/36.f;
        }
        upload(w,packed,bytes,q);upload(loaded,input,words*sizeof(float),q);
        upload(choices,ranks.data(),sizeof(ranks),q);
        TIDE_GPU(MemsetAsync(candidate.p,255,Total*sizeof(float),q));
        TIDE_GPU(MemsetAsync(gold.p,255,Total*sizeof(float),q));
        Mat matrix;matrix.data=w;matrix.stride=row_bytes(kind,R);matrix.type=kind;
        matrix.cols=R;matrix.rows=H;
        int cursor=0;
        auto take=[&](int size){auto p=loaded.p+cursor;cursor+=size;return p;};
        const auto gamma=take(H),initial=take(Width*H),delta=take(Width*D),gain=take(Width*4);
        const auto small=take(Width*R),routed=take(Width*K*D),common=take(Width*D),gate=take(Width),last=take(Width*4);
        require(cursor==words,"incomplete input fixture");
        // Same-format controls share a packed region. A mixed view uses
        // its own second region with the reduction matrix's true row pitch.
        HC mixer{};mixer.gamma=gamma;mixer.restore=matrix;mixer.reduce=matrix;
        if(kind==14){mixer.reduce.data=w.p+region;mixer.reduce.type=8;}
        mixer.reduce.rows=R;mixer.reduce.cols=H;mixer.reduce.stride=row_bytes(mixer.reduce.type,H);
        mixer.inject=mixer.reduce;mixer.inject.rows=4;
        require(mixer.reduce.stride*R==size_t(kind==14?bytes-region:bytes),"synthetic projection length");
        Tile tile;Scratch scratch(2048);
        Panels plan;plan.enabled=false;
        require(!lift(q,plan,matrix,small,gamma,candidate,1)&&!Join{candidate.p,last,&plan}.apply(
                q,1,routed,common,gate,choices),"control path active");
        plan.enabled=true;
        for(int n=1;n<=Width;++n){
            int offset=Per*n*(n-1)/2;
            auto run=[&](float* begin,bool combined){
                float* residual=begin+offset;
                float* norm=residual+n*H;
                float* after=norm+n*H;
                float* reduced=after+n*H;
                duplicate(residual,initial,n*H*sizeof(float),q);
                if(combined){
                    add_and_norm<<<4*n,256,0,q>>>(residual,delta,gain,gamma,norm);
                    require(lift(q,plan,matrix,small,norm,reduced,n),"missing merged four-channel projection");
                }else{
                    inject<<<n*H/256,256,0,q>>>(residual,delta,gain);
                    rms<<<4*n,256,0,q>>>(residual,gamma,norm,D,4);
                    if(n==1)mv(q,matrix,small,mask);
                    else mm(q,matrix,small,mask,n);
                    combine_gate<<<dim3(D/256,n),256,0,q>>>(norm,mask,reduced);
                }
                duplicate(after,residual,n*H*sizeof(float),q);
                if(combined){
                    require(Join{after,last,&plan}.apply(q,n,routed,common,gate,choices),"missing routed residual");
                }else{
                    merge_experts<<<dim3(D/256,n),256,0,q>>>(routed,common,gate,choices,moe);
                    inject<<<n*H/256,256,0,q>>>(after,moe,last);
                }
                // Exercise the production owner and its actual transition,
                // not just isolated local arithmetic. One row uses the
                // scalar path; wider batches use the real tile scratch.
                auto saved=reduced+n*D;
                if(n==1){
                    scratch.panels.enabled=combined;
                    duplicate(saved,initial,H*sizeof(float),q);
                    duplicate(scratch.out,delta,D*sizeof(float),q);
                    duplicate(scratch.inj,gain,4*sizeof(float),q);
                    residual_contract(q,mixer,saved,scratch);
                    duplicate(saved+H,scratch.in,D*sizeof(float),q);
                    duplicate(saved+H+D,scratch.inj,4*sizeof(float),q);
                }else{
                    tile.panels.enabled=combined;
                    duplicate(tile.hc,initial,n*H*sizeof(float),q);
                    duplicate(tile.out,delta,n*D*sizeof(float),q);
                    duplicate(tile.inj,gain,n*4*sizeof(float),q);
                    tile.contract(q,mixer,n,nullptr,true);
                    duplicate(saved,tile.hc,n*H*sizeof(float),q);
                    duplicate(saved+n*H,tile.x,n*D*sizeof(float),q);
                    duplicate(saved+n*(H+D),tile.inj,n*4*sizeof(float),q);
                }
            };
            run(gold,false);run(candidate,true);
        }
        require(scratch.panels.lifts==1&&scratch.panels.residual_norms==1&&
                tile.panels.lifts==Width-1&&tile.panels.residual_norms==Width-1,"unreached residual fast path");
        std::vector<float> expected(Total);
        fetch(expected.data(),gold,Total*sizeof(float),q);
        fetch(out,candidate,Total*sizeof(float),q);q.wait();
        require(!std::memcmp(expected.data(),out,Total*sizeof(float)),"fused residual drift");
        counts[0]=plan.lifts;counts[1]=plan.expert_joins;
        counts[2]=scratch.arena.size*sizeof(float);counts[3]=tile.arena.size*sizeof(float);
        counts[4]=scratch.compact.size*sizeof(__half);
        return 0;
    }catch(const std::exception& e){std::fprintf(stderr,"%s\n",e.what());return 1;}
}
