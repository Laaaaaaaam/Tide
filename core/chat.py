"""Local single-user console. No port, history file, telemetry or third-party runtime."""
from native import Native,ROOT,sources
from bpe import BPE
import argparse,sys
from metrics import Observe,line
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights',default=ROOT.parent/'iq4')
    parser.add_argument('--ctx',type=int,default=2048)
    parser.add_argument('--cache',type=int,default=-1)
    parser.add_argument('--host-cache',type=int,default=-1)
    parser.add_argument('--supply-lanes',type=int,choices=[1,2],default=2)
    parser.add_argument('--policy',choices=('legacy','settled','recent','auto'),default='auto')
    parser.add_argument('--prefetch-first',action='store_true')
    parser.add_argument('--resident-first',action='store_true',help='issue hot experts before CPU routing in scalar decode')
    parser.add_argument('--single-stream',action='store_true',help='do not overlap ready experts and weight copies')
    parser.add_argument('--kv-local-tokens',type=int,default=32768,help='minimum GPU KV span before optional host mapping')
    parser.add_argument('--kv-host-mib',type=int,default=0,help='mapped host KV byte budget in MiB (0 disables)')
    parser.add_argument('--study-cache',action='store_true',help='simulate four cold GPU cache sizes with integer IDs only; show with --stats')
    parser.add_argument('--host-stage',choices=('off','spread','sweep'),default='off',help='temporarily use empty pinned cache slots as staging')
    parser.add_argument('--prefill',type=int,choices=(1,4,8),default=4,help='maximum number of input rows per tile')
    parser.add_argument('--learn-prefix',action='store_true',help='learn an exact token boundary for edited long prompts')
    parser.add_argument('--separate-projections',action='store_true',help='use the reference projection kernels')
    parser.add_argument('--shipping',type=int,choices=(0,2,4,8),default=0,help='expert dispatch segment width (0 keeps reference path)')
    parser.add_argument('--lookup',type=int,choices=range(4),default=0,help='context-only proposal depth (off by default)')
    parser.add_argument('--mtp',type=int,choices=range(5),default=0)
    parser.add_argument('--limit',type=int,default=256)
    parser.add_argument('--prompt')
    parser.add_argument('--stats',action='store_true',help='show first-token, decode and whole-turn timing')
    cfg=parser.parse_args()
    if cfg.single_stream and cfg.resident_first:parser.error('--resident-first requires overlapping streams')
    if cfg.limit<1:parser.error('positive output limit required')
    codec=BPE(sources(cfg.weights)[0])
    turns=[]
    with Native(cfg.weights,cfg.ctx,cfg.cache,bool(cfg.mtp),cfg.host_cache,cfg.supply_lanes,cfg.prefetch_first,cfg.kv_local_tokens,cfg.kv_host_mib) as e:
        e.policy(cfg.policy,cfg.study_cache);e.lookup_depth(cfg.lookup);e.shipping(cfg.shipping);e.host_stage(cfg.host_stage)
        e.panels(not cfg.separate_projections);e.learn_prefix=cfg.learn_prefix;e.prefill_width=cfg.prefill
        if cfg.single_stream:e.overlap(False)
        if cfg.resident_first:e.resident_first()
        print(e.name,'· 本地文本 · /new 清空对话，/quit 退出。',file=sys.stderr)
        while True:
            try:question=cfg.prompt if cfg.prompt is not None else input('你 > ')
            except EOFError:break
            if cfg.prompt is None:
                if question.strip()=='/quit':break
                if question.strip()=='/new':
                    e.reset();turns.clear();continue
                if not question.strip():continue
            request=turns+[dict(role='user',content=question)]
            observation=Observe(e) if cfg.stats else None
            ids=codec.chat(request)
            limit=min(cfg.limit,e.context-len(ids)+1)
            if limit<=0:
                if cfg.prompt is not None:parser.error('context exceeded')
                print('上下文已满，请输入 /new。');continue
            if cfg.prompt is None:print('潮汐 > ',end='',flush=True)
            pieces=[]
            source=e.stream(ids,limit,cfg.mtp,reuse=True,adaptive=True)
            if observation:source=observation.tokens(source)
            for piece in codec.pieces(source):
                pieces.append(piece);print(piece,end='',flush=True)
            print()
            if observation:print(line(observation.finish(len(ids))),file=sys.stderr)
            if cfg.prompt is not None:return
            turns=request+[dict(role='assistant',content=''.join(pieces))]
if __name__=='__main__':
    try:main()
    except KeyboardInterrupt:pass