"""Bounded CPU-only state machine: simulated token decisions, real session logic."""
from native import Native
from pathlib import Path
import json, random
def pick(ids):
    x=7
    for i in ids:x=(x*19+i*23+1)%223
    return x+1
class Tape(Native):
    def __init__(self,flaws=0):
        self.context=1024;self.ptr=1;self.lib=self;self.mtp=True;self.flaws=flaws
        self.reset()
    def reset(self):
        self.hist=[];self.prefixes={};self.rec={};self.accepted=self.verified=self.reused=0
        self.live=None;self.live_extra=0;self.plan=None;self.drafts=0
    def stats(self):return dict(position=len(self.hist))
    def pressure(self):pass
    def tide_prefix(self,ptr,slot,restore):
        if restore:
            self.hist=self.rec[slot][:]
            self.rec={k:r for k,r in self.rec.items() if len(r)<=len(self.hist)}
        else:self.rec[slot]=self.hist[:]
        return len(self.hist)
    def tide_head(self,ptr):
        assert self.hist
        return pick(self.hist)
    def consume(self,token):
        self.hist.append(token);return pick(self.hist)
    def batch(self,tokens,mode):
        top=[]
        for token in tokens:
            if top and mode==2 and token!=top[-1]:break
            top.append(self.consume(token))
        return len(top),top
    def predict(self,seed,j):
        self.drafts+=1
        if not j:self.shadow=self.hist[:]
        self.shadow.append(seed)
        return pick(self.shadow)+int(self.flaws==j+1)
def direct(prompt,n,stops=()):
    ids=list(prompt)
    for _ in range(n):
        t=pick(ids)
        if t in stops:break
        ids.append(t)
    return ids[len(prompt):]
def test():
    rng=random.Random(1009)
    cases=0
    for tiled in [True,False]:
        for depth in range(5):
            for wrong in range(4):
                for n in [1,2,5,8,16,23]:
                    old=[rng.randrange(250) for _ in range(11)]
                    m=Tape(wrong)
                    def ask(prompt,k,**kwargs):
                        return list(m.stream(prompt,k,depth,reuse=True,tiled=tiled,anchor=5,**kwargs))
                    result=ask(old,n)
                    assert result==direct(old,n)
                    if n<=2:assert m.drafts<=max(0,n-2)
                    assert m.live[0]==tuple(old+result[:-1])
                    next_turn=old+result+[246,249]
                    assert ask(next_turn,7)==direct(next_turn,7)
                    assert m.live_extra==n-1 and m.reused==len(old)+n-1
                    edit=old[:5]+[250,251,252]
                    assert ask(edit,6)==direct(edit,6)
                    assert m.reused==5 and m.live_extra==0
                    stream=m.stream(edit+[235],12,depth,reuse=True,tiled=tiled)
                    next(stream);next(stream);stream.close()
                    assert m.live is None
                    assert ask(edit,4)==direct(edit,4)
                    assert list(m.stream(edit,6,depth,reuse=False))==direct(edit,6)
                    assert m.live is None and m.reused==0
                    cases+=1
    m=Tape();a=[3,10,5];expect=direct(a,20);end=expect[5]
    result=list(m.stream(a,30,3,reuse=True,stops=(end,)))
    assert result==direct(a,30,(end,)) and m.live[0]==tuple(a+result)
    follow=a+result+[240]
    assert list(m.stream(follow,4,3,reuse=True))==direct(follow,4)
    assert m.reused==len(a)+len(result)
    proof=dict(cases=cases,synthetic=True,terminal_length=True,terminal_eos=True,abandoned=True,branch_edit=True,opt_out=True)
    print(proof);Path('sessions.json').write_text(json.dumps(proof,indent=2))
if __name__=='__main__':test()