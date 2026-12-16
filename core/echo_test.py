"""The real request planner/streamer on a deterministic fake target. No weights."""
from echo import Echo
from bpe import END
from session_test import Tape,direct
from pathlib import Path
import json,random
class Repeater(Tape):
    # A tiny causal target which can deviate from a repeat at any draft slot.
    def __init__(self,switch=0):
        self.switch=switch;super().__init__()
    def decision(self,ids):
        m=len(ids)-self.prompt_size
        if self.switch and m==self.switch:return 240
        return ids[-12]
    def consume(self,token):
        self.hist.append(token)
        return self.decision(self.hist) if len(self.hist)>=12 else 0
    def predict(self,seed,j):
        self.drafts+=1
        if not j:self.shadow=self.hist[:]
        self.shadow.append(seed);return self.decision(self.shadow)
    def ask(self,prompt,limit,lookup,depth,stop=(),tiled=True):
        self.lookup_depth(lookup);self.prompt_size=len(prompt)
        return list(self.stream(prompt,limit,depth,stops=stop,reuse=True,tiled=tiled))
def basic():
    seq=list(range(1,9));special=END+1
    # Exact, divergent and ambiguous suffixes, control boundaries and stop tokens.
    assert Echo(seq+[71,72,73]+seq).suggest(3,())==[71,72,73]
    assert Echo(seq+[71,72,73]+seq).suggest(3,(72,))==[71]
    assert Echo(seq+[71,72,73]+seq+[71,91,92]+seq).suggest(3,())==[71]
    assert Echo(seq+[71,72,73]+seq+[99]+seq).suggest(3,())==[]
    assert Echo(seq+[71,special,73]+seq).suggest(3,())==[71]
    assert Echo(seq+[71,72,73]+seq[:3]+[special]+seq[3:]).suggest(3,())==[]
    assert Echo(seq+[71,72,73]+[200]*9000+seq).suggest(3,())==[]
    # Matching the low fingerprint bits is not enough: require an exact suffix.
    assert Echo(seq+[71,72,73]+[91,92,93]+seq[3:]).suggest(3,())==[]
    e=Echo(seq+[71,72,73]+seq)
    assert e.settle([71,72],[9])==0 and not e.suggest(3,()) and not e.suggest(3,())
    assert e.suggest(3,())==[71,72,73]
    e.push(71);assert e.settle([72,73],[72,73,74])==2
    try:e.settle([7],[7])
    except RuntimeError:pass
    else:raise AssertionError('short verifier result accepted')
    # Push across the circular boundary after initialization and check that
    # proposal IDs, if any, follow an exact live suffix in this request.
    source=[];r=random.Random(312);e=Echo(source);hits=0
    for i in range(17408):
        nxt=i%23 if i%173<114 else (special if i%47==0 else r.randrange(200))
        e.push(nxt);source.append(nxt)
        if i%11:continue
        guess=e.suggest(3,())
        if not guess:continue
        assert 1<=len(guess)<=3 and max(guess)<END
        window=source[-e.WINDOW:];needle=window[-e.MIN:]+guess
        assert bytes(x if x<256 else 255 for x in needle) in bytes(x if x<256 else 255 for x in window)
        hits+=1
    assert hits>300
    return hits
def main():
    hits=basic()
    prompt=list(range(1,13))*4
    rows=kept=bad=cases=batches=0
    for wrong in (0,1,2,3,5):
        for depth in (0,2):
            for lookup in (1,2,3):
                for limit in (1,2,3,4,5,7,12,17,22):
                    for stop in ((),(9,)):
                        m=Repeater(wrong)
                        ref=Repeater(wrong).ask(prompt,limit,0,0,stop,False)
                        assert m.ask(prompt,limit,lookup,depth,stop)==ref
                        assert m.live and tuple(m.hist)==m.live[0]
                        assert m.lookup_kept<=m.lookup_rows
                        if limit<3:assert m.lookup_rows==0
                        if wrong==0 and limit>=5 and not stop:assert m.lookup_kept and not m.drafts
                        rows+=m.lookup_rows;kept+=m.lookup_kept
                        bad+=m.lookup_rejected;batches+=m.lookup_batches;cases+=1
                        follow=prompt+ref+[83,84]
                        assert m.ask(follow,9,lookup,depth)==Repeater(wrong).ask(follow,9,0,0)
                        assert m.reused==len(prompt)+len(ref)-int(len(ref)==limit)
    # Unrelated request, no proposal migration, no marker leakage.
    m=Tape();m.lookup_depth(3);q=list(range(10,57))
    assert list(m.stream(q,5,reuse=True))==direct(q,5) and not m.lookup_batches
    assert 0<kept<rows and 0<bad<batches
    proof=dict(cases=cases,synthetic=True,ring_cases=hits,expressed=rows,confirmed=kept,
               tiles=batches,rejections=bad,exact=True,isolation=True)
    print(proof);Path('echo.json').write_text(json.dumps(proof,indent=2))
if __name__=='__main__':main()