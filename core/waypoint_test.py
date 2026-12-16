"""Synthetic CPU oracle only. All positions are integer token IDs, not model text."""
import json,random
from pathlib import Path
from session_test import Tape,pick,direct
from waypoint import place
class FastTape(Tape):
    def __init__(self):
        super().__init__()
        self.context=8192
        self.learn_prefix=True
        self.heads=self.returns=0
        self.prefill_width=8
        self.sizes=[]
    def tide_give_back(self,ptr,mb):
        assert mb==0
        self.returns+=1
        return 52
    def tide_head(self,ptr):
        self.heads+=1
        return super().tide_head(ptr)
    def batch(self,ids,mode):
        assert 1<=len(ids)<=(4 if mode==2 else self.prefill_width)
        self.sizes.append(len(ids))
        if mode==2:return super().batch(ids,mode)
        self.hist.extend(ids)
        return len(ids),[-1]*(len(ids)-1)+[pick(self.hist) if mode else -1]
class BoundTape(Tape):
    # Invoke the real Python/native boundary with a fake physical-memory
    # gauge. No GPU allocations and no artificial pressure on this machine.
    def __init__(self,free):
        super().__init__()
        self.meter=self;self.free=free;self.submitted=[]
    def read(self):return self.free
    def batch(self,ids,mode):
        from native import Native
        return Native.batch(self,ids,mode)
    def tide_batch(self,ptr,ids,n,mode,out):
        self.submitted.append([n,mode])
        self.hist.extend(ids)
        if mode:out[n-1]=pick(self.hist)
        return n
def pressure_paths():
    cases=0
    for free in (0,1,2099,2100,6000):
        for length in (5,6,7,8):
            for final in (0,1):
                m=BoundTape(free)
                ids=list(range(1,length+1))
                n,out=m.batch(ids,final)
                expected=0<free<2100
                assert m.physical_splits==int(expected)
                assert m.submitted==([[4,0],[length-4,final]] if expected else [[length,final]])
                assert m.hist==ids and n==len(ids)
                assert out==[-1]*(length-1)+[pick(ids) if final else -1]
                try:m.batch(ids,2)
                except ValueError:pass
                else:raise AssertionError('wide verifier')
                assert m.hist==ids
                cases+=1
    return cases
def ask(m,p,boundary=0,reuse=True,count=2):
    value=list(m.stream(p,count,0,reuse=reuse,anchor=boundary))
    assert value==direct(p,count) and len(m.prefixes)<=2
    assert m.hist[:len(p)]==p
    return m.reused
def main():
    rng=random.Random(29571);n=2940
    base=[rng.randrange(256) for _ in range(n)]
    def change(p,pos):
        s=p[:]
        s[pos]=(s[pos]+1)%256
        return s
    m=FastTape();steps=[]
    steps.append(ask(m,base))
    first=m.planned_anchor
    b=change(base,2675);steps.append(ask(m,b))
    second=m.planned_anchor
    d=change(b,2675);steps.append(ask(m,d))
    assert steps==[0,2572,2672] and first==2572 and second==2672
    assert m.heads==0 and m.deferred_heads==2
    assert ask(m,d[:second],count=1)==second and m.restored_heads==m.heads==1
    assert ask(m,d[:second],count=1)==second and m.heads==1
    assert ask(m,change(d,second-1))==0
    assert ask(m,d,reuse=False)==0 and not m.prefixes and m.live is None
    cases=exact=0
    for size in [99,511,512,513,652,1025,2048,2940,4099]:
        source=[rng.randrange(256) for _ in range(size)]
        for boundary in [0,17,size//3]:
            mark=place(tuple(source),boundary,None)
            for pos in sorted({0,size//2,max(0,mark-1),min(size-1,mark),size-1}):
                model=FastTape()
                assert ask(model,source,boundary)==0
                if mark:
                    assert model.prefixes[0]==(tuple(source[:mark]),None)
                    assert model.deferred_heads==1
                altered=change(source,pos)
                assert ask(model,altered,boundary)==(mark if mark<=pos else 0)
                landmark=model.prefixes.get(0)
                if landmark:
                    assert ask(model,list(landmark[0]),count=1)==len(landmark[0])
                    assert model.heads==1
                    exact+=1
                assert ask(model,altered,reuse=False)==0 and not model.prefixes
                cases+=1
    widths=[]
    for width in [1,4,8]:
        for tail in range(width):
            sample=FastTape();sample.prefill_width=width
            prefix=base[:width*2+tail]
            assert ask(sample,prefix,0,False,1)==0
            assert sample.sizes==[width,width]+([tail] if tail else [])
            widths.append(sample.sizes)
    stopped=FastTape()
    assert not list(stopped.stream(base,2,cancel=lambda:bool(stopped.hist)))
    assert stopped.sizes==[8] and stopped.returns==1 and not stopped.live
    assert ask(stopped,base[:23],count=1)==0 and stopped.sizes==[8,8,8,7]
    proof=dict(synthetic=True,widths=widths,pressure_boundaries=pressure_paths(),cancel_return=True,steps=steps,length=n,shared=2675,cases=cases,exact=exact,slots=2,
               previous_mismatch=True,no_reuse=True)
    print(proof)
    Path('waypoints.json').write_text(json.dumps(proof,indent=2))
if __name__=='__main__':main()