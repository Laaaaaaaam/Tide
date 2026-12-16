#pragma once
#include "attention.cuh"
#include "delivery.hpp"
namespace tide {
// Fixed-shape ABI for the 35B-A3B checkpoint. Require precise names, strides
// and formats; no guessing from file names or loading foreign executable code.
// This sidecar preserves the checkpoint's unit-offset RMS parameters. Trunk
// GGUF already contains multipliers; applying the shift to both would be wrong.
__global__ void materialize_gamma(float* w,int count){
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j<count)w[j]+=1.0f;
}
struct Dense {
    const GGUF& file;
    Storage<Byte> pool;
    std::map<string,Bytes> device;
    static size_t footprint(const GGUF& g,bool next=false){return DensePlan(g,next).size;}
    Dense(const GGUF& g,Stream s,bool raw_sidecar=false,bool next=false):file(g) {
        if(raw_sidecar)require(g.labels.at("general.architecture")=="qwen4exp-mtp","draft normalization encoding");
        const DensePlan plan(g,next);
        int gammas=0;pool.alloc(plan.size);
        for(const auto& segment:plan.ranges)
            upload(pool.p+segment.target,g.view.data+segment.source,segment.bytes,s);
        for(const auto& entry:plan.entries){
            const auto& name=*entry.name;
            const auto& tensor=*entry.tensor;
            Byte* p=pool.p+entry.target;
            if(raw_sidecar&&tensor.type==0){
                require(name.find("norm")!=string::npos&&tensor.cols<=H&&tensor.rows==1&&
                        tensor.planes==1,"unexpected draft gamma");
                int width=int(tensor.cols);
                materialize_gamma<<<(width+255)/256,256,0,s>>>(reinterpret_cast<float*>(p),width);
                ++gammas;
            }
            device.emplace(name,p);
        }
        require(!raw_sidecar||gammas==9,"sidecar gamma count");
    }
    Mat get(const string& name,int columns,int rows=1,int fmt=-1,int planes=1)const{
        const auto& a=file.at(name,columns,rows,planes,fmt);
        return Mat(device.at(name),a);
    }
    const float* norm(const string& name,int width,int n=1)const{
        return reinterpret_cast<const float*>(get(name,width,n,0).data);
    }
    HC mixer(const string& prefix,bool inject=true)const{
        HC x;
        x.gamma=norm(prefix+"norm.weight",H);
        x.reduce=get(prefix+"down.weight",H,R);
        x.restore=get(prefix+"up.weight",R,H);
        if(inject)x.inject=get(prefix+"inject.weight",H,4);
        return x;
    }
    HC future_mixer(const string& prefix,bool inject=true)const{
        HC x;
        x.gamma=norm(prefix+"hc_norm.weight",H);
        x.reduce=get(prefix+"input_mix_weight_down.weight",H,R);
        x.restore=get(prefix+"input_mix_weight_up.weight",R,H);
        if(inject)x.inject=get(prefix+"block_inject_weight.weight",H,4);
        return x;
    }
    Block block(int i)const{
        string b="blk."+std::to_string(i)+".";
        Block v;
        v.pre=mixer(b+"hc_attn_");v.post=mixer(b+"hc_ffn_");
        if(i!=40&&i%4!=3){
            auto& w=v.recurrent;
            w.qkv=get(b+"attn_qkv.weight",D,Channels);
            w.z=get(b+"attn_gate.weight",D,HV*S);
            w.alpha=get(b+"ssm_alpha.weight",D,HV);
            w.beta=get(b+"ssm_beta.weight",D,HV);
            w.a=norm(b+"ssm_a",HV);w.bias=norm(b+"ssm_dt.bias",HV);
            w.conv=norm(b+"ssm_conv1d.weight",4,Channels);
            w.gamma=norm(b+"ssm_norm.weight",S);
            w.out=get(b+"ssm_out.weight",HV*S,D);
        }else{
            auto& w=v.att;
            w.q=get(b+"attn_q.weight",D,2*HD*Q);w.k=get(b+"attn_k.weight",D,HD*KV);
            w.v=get(b+"attn_v.weight",D,HD*KV);w.out=get(b+"attn_output.weight",HD*Q,D);
            w.qn=norm(b+"attn_q_norm.weight",HD);w.kn=norm(b+"attn_k_norm.weight",HD);
            w.iq=get(b+"indexer.q_proj.weight",D,4*IndexWidth);
            w.ik=get(b+"indexer.k_proj.weight",D,IndexWidth);
            w.iqn=norm(b+"indexer.q_norm.weight",IndexWidth);w.ikn=norm(b+"indexer.k_norm.weight",IndexWidth);
        }
        auto& m=v.moe;
        m.router=get(b+"ffn_gate_inp.weight",D,E);
        m.ss=get(b+"ffn_gate_inp_shexp.weight",D);
        m.sg=get(b+"ffn_gate_shexp.weight",D,F);m.su=get(b+"ffn_up_shexp.weight",D,F);
        m.sd=get(b+"ffn_down_shexp.weight",F,D);
        if(i==40){
            m.gate=get(b+"ffn_gate_exps.weight",D,F,13,E).data;
            m.up=get(b+"ffn_up_exps.weight",D,F,13,E).data;
            m.down=get(b+"ffn_down_exps.weight",F,D,13,E).data;
            return v;
        }
        m.gate=file.at(b+"ffn_gate_exps.weight",D,F,E,23).data;
        m.up=file.at(b+"ffn_up_exps.weight",D,F,E,23).data;
        m.down=file.at(b+"ffn_down_exps.weight",F,D,E,12).data;
        return v;
    }
    PLE ngram_weights()const{
        PLE a;
        a.k=get("blk.1.ple_key.weight",D,H);
        a.v=get("blk.1.ple_value.weight",D,D);
        a.cn=norm("blk.1.ple_norm_conv.weight",H);
        a.kn=norm("blk.1.ple_norm_key.weight",H);
        a.qn=norm("blk.1.ple_norm_query.weight",H);
        a.conv=reinterpret_cast<const __half*>(get("blk.1.ple_conv1d.weight",4,H,1).data);
        return a;
    }
};
struct Future {
    Dense dense;
    Mat embed,history;
    const float *embedding_norm,*history_norm;
    HC final_mix;
    Block block;
    Memory kv;
    Future(const GGUF& file,Stream s,int cap):dense(file,s,!file.joined,file.joined) {
        if(file.joined){
            // Packed input projection is [embedding | hidden] per row, Q5_K.
            // Each half keeps the original row stride. No temporary conversion.
            string base="blk.40.nextn.";
            embed=dense.get(base+"eh_proj.weight",2*D,D,13);
            history=embed;history.data+=row_bytes(13,D);history.cols=embed.cols=D;
            embedding_norm=dense.norm(base+"enorm.weight",D);
            history_norm=dense.norm(base+"hnorm.weight",H);
            final_mix=dense.mixer(base+"hc_head_",false);
            block=dense.block(40);
            kv.reserve(cap);
            return;
        }
        embed=dense.get("mtp.fc_embedding.weight",D,D);history=dense.get("mtp.fc_hidden.weight",D,D);
        embedding_norm=dense.norm("mtp.pre_fc_norm_embedding.weight",D);
        history_norm=dense.norm("mtp.pre_fc_norm_hidden.weight",H);
        final_mix=dense.future_mixer("mtp.hyper_connection_mixer.",false);
        string pre="mtp.layers.0.";
        block.pre=dense.future_mixer(pre+"attn_hyper_connection.");
        block.post=dense.future_mixer(pre+"mlp_hyper_connection.");
        string b=pre+"self_attn.";
        auto& w=block.att;
        w.q=dense.get(b+"q_proj.weight",D,2*Q*HD);w.k=dense.get(b+"k_proj.weight",D,KV*HD);
        w.v=dense.get(b+"v_proj.weight",D,KV*HD);w.out=dense.get(b+"o_proj.weight",Q*HD,D);
        w.qn=dense.norm(b+"q_norm.weight",HD);w.kn=dense.norm(b+"k_norm.weight",HD);
        w.iq=dense.get(b+"indexer.index_qk_proj.weight",D,5*IndexWidth);
        w.ik=w.iq;w.ik.data+=4*IndexWidth*w.iq.stride;w.ik.rows=IndexWidth;w.iq.rows=4*IndexWidth;
        w.iqn=dense.norm(b+"indexer.q_layernorm.weight",IndexWidth);
        w.ikn=dense.norm(b+"indexer.k_layernorm.weight",IndexWidth);
        b=pre+"mlp.";
        auto& m=block.moe;
        m.router=dense.get(b+"gate.weight",D,E);m.ss=dense.get(b+"shared_expert_gate.weight",D);
        m.sg=dense.get(b+"shared_expert.gate_proj.weight",D,F);
        m.su=dense.get(b+"shared_expert.up_proj.weight",D,F);
        m.sd=dense.get(b+"shared_expert.down_proj.weight",F,D);
        m.gate=dense.get(b+"experts.gate_up_proj",D,2*F,8,E).data;
        m.down=dense.get(b+"experts.down_proj",F,D,8,E).data;
        kv.reserve(cap);
    }
};
} // namespace tide