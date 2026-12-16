"""Optional request-local repeated text proposal. Never used as an answer.
Only the target model may commit a token. No file, model, cache or process global
history is consulted. Bounded arrays expire with the request generator.
"""
from array import array
from bpe import END
class Echo:
    # 8192 tokens + chain pointers, 2048 heads. No dictionary of prompt strings.
    WINDOW=8192;BUCKETS=2048;MIN=7;MAX=40;PROBES=8
    def __init__(self,prompt):
        self.tokens=array('i',[0])*self.WINDOW
        self.prev=array('i',[-1])*self.WINDOW
        self.head=array('i',[-1])*self.BUCKETS
        self.mask=self.WINDOW-1;self.fingerprint=0;self.count=0;self.clean=0
        self.cooldown=0;self.strikes=0
        for tok in prompt[-self.WINDOW:]:self.push(tok)
    def push(self,token):
        seq=self.count;slot=seq&self.mask;self.count+=1
        self.tokens[slot]=token
        if not 0<=token<END:
            self.fingerprint=0;self.clean=0;self.prev[slot]=-1;return
        self.clean+=1
        # Unsigned arithmetic modulo 2^32. Shifting out the oldest token
        # leaves at most four IDs in the rolling fingerprint. Collisions are
        # harmless: every candidate suffix must pass an exact comparison.
        v=(token*2654435761)&0xffffffff
        h=self.fingerprint=((self.fingerprint<<8)^v)&0xffffffff
        bucket=(h^(h>>11)^(h>>22))&(self.BUCKETS-1)
        if self.clean>=self.MIN:
            self.prev[slot]=self.head[bucket];self.head[bucket]=seq
        else:self.prev[slot]=-1
    def suggest(self,allowed,stops):
        if self.cooldown:
            self.cooldown-=1;return []
        if allowed<=0 or self.clean<self.MIN:return []
        allowed=min(3,allowed)
        end=self.count-1;begin=max(0,self.count-self.WINDOW)
        src=self.prev[end&self.mask]
        best=self.MIN-1;result=[]
        for _ in range(self.PROBES):
            if src-begin+1<self.MIN or src>=end:break
            size=0;limit=min(self.MAX,self.clean,src-begin+1)
            while size<limit and self.tokens[(src-size)&self.mask]==self.tokens[(end-size)&self.mask]:
                size+=1
            if size>=self.MIN and size>=best:
                offer=[]
                for step in range(1,min(end-src,allowed)+1):
                    tok=self.tokens[(src+step)&self.mask]
                    if not 0<=tok<END or tok in stops:break
                    offer.append(tok)
                if size>best:best=size;result=offer
                else:
                    # Equal evidence with conflicting continuations: propose the
                    # common prefix only. Never treat a tie as confirmation.
                    j=0
                    while j<min(len(result),len(offer)) and result[j]==offer[j]:j+=1
                    del result[j:]
            src=self.prev[src&self.mask]
        return result
    def settle(self,guesses,truth):
        # A target tile returns each matched prediction and a final bonus
        # (or corrective) target. Never train on an unverified continuation.
        valid=len(truth)-1
        if not 0<=valid<=len(guesses) or truth[:valid]!=guesses[:valid]:
            raise RuntimeError('inconsistent target acceptance')
        if valid<len(guesses) and truth[-1]==guesses[valid]:
            raise RuntimeError('unexpected target frontier')
        if not valid:
            self.strikes=min(4,self.strikes+1);self.cooldown=1<<self.strikes
        elif valid==len(guesses):
            self.strikes=0
        return valid
