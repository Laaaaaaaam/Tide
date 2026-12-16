"""Pure CPU regression vs the original uncompressed Tide priority queue. No real tokenizer asset."""
import heapq,re,unicodedata,json
from pathlib import Path
from bpe import BPE,spans
def prior(text):
    """Byte-level pretokenization without platform locale or a regex dependency."""
    n=len(text);i=0
    # Unicode White_Space excludes ASCII information separators.
    category=[unicodedata.category(c)[0] for c in text]
    space=[v.isspace() and v not in '\x1c\x1d\x1e\x1f' for v in text]
    while i<n:
        a=i
        if text[i]=="'":
            m=re.match(r"'(?:[sStTmMdD]|[rR][eE]|[vV][eE]|[lL][lL])",text[i:i+3])
            if m:
                i+=len(m[0]);yield text[a:i];continue
        j=i+int(text[i] not in '\r\n' and category[i] not in 'LN' and i+1<n and category[i+1] in 'LM')
        if category[j] in 'LM':
            i=j+1
            while i<n and category[i] in 'LM':i+=1
        elif category[i]=='N':i+=1
        else:
            j=i+int(text[i]==' ')
            if j<n and not space[j] and category[j] not in 'LMN':
                i=j+1
                while i<n and not space[i] and category[i] not in 'LMN':i+=1
                while i<n and text[i] in '\r\n':i+=1
            elif space[i]:
                newline=-1
                while i<n and space[i]:
                    if text[i] in '\r\n':newline=i
                    i+=1
                if newline>=0:i=newline+1
                elif i<n and i-a>=2:i-=1
            else:i+=1
        yield text[a:i]
class Baseline:
    def piece(self,data):
        whole=self.lookup.get(data)
        if whole is not None:return [whole]
        ids=[self.first[x] for x in data];n=len(ids)
        left=list(range(-1,n-1));right=list(range(1,n+1));pending=[]
        def offer(i):
            if 0<=i<n and right[i]<n:
                j=right[i]
                pair=self.merge.get((ids[i],ids[j]))
                if pair:heapq.heappush(pending,(pair[0],i,j,ids[i],ids[j],pair[1]))
        for i in range(n-1):offer(i)
        while pending:
            _,i,j,a,b,value=heapq.heappop(pending)
            if ids[i]!=a or ids[j]!=b or right[i]!=j:continue
            ids[i]=value;ids[j]=-1
            k=right[j];right[i]=k
            if k<n:left[k]=i
            offer(left[i]);offer(i)
        return [i for i in ids if i>=0]

import random,tracemalloc,gc
r=random.Random(4451)
old=Baseline.__new__(Baseline);new=BPE.__new__(BPE)
terms={i:bytes([i]) for i in range(256)};terms_rev={v:k for k,v in terms.items()}
old.merge={};new.merge={}
def pair(a,b):
    rank=100000+len(old.merge)
    token=terms[a]+terms[b]
    idx=terms_rev.setdefault(token,246000-len(terms))
    terms[idx]=token
    old.merge[(a,b)]=(rank,idx);new.merge[(a<<18)|b]=(rank<<18)|idx
    return idx
roots=list(b"abc_ +:")+[0xff,0xc3,0x81]
for a in roots:
    for b in roots:pair(a,b)
for a in roots[:3]:
    t=terms_rev[terms[a]*2]
    for _ in range(11):t=pair(t,t)
for _ in range(1200):
    choices=roots+list(terms)[256:]
    a,b=r.choice(choices),r.choice(choices)
    if (a,b) not in old.merge and len(terms[a])+len(terms[b])<32:pair(a,b)
for model in [old,new]:
    model.first=list(range(256));model.terms=terms;model.lookup=terms_rev
cases=[b'',b'a',b'aab',b'a+'*255+b'c',b'a'*511+b'a',b'a'*512+b'_',b'a'*8192+b'?']
for n in [7,31,63,255,511,512,513,1025]:
    for _ in range(34):cases.append(bytes(r.choices(roots,k=n)))
for data in cases:
    ref=old.piece(data);got=new.piece(data)
    assert ref==got and b''.join(terms[x] for x in got)==data
alpha='Aa1_ !óé\u200b\u200c\u200d\u0301\u20dd\u3000\n\r\t\x1d蓝🌊\ufe0f'
for _ in range(150):
    words=''.join(r.choices(alpha,k=r.randrange(320)))
    assert list(spans(words))==list(prior(words))
def peak(m):
    gc.collect();tracemalloc.start()
    out=m.piece(cases[6])
    used=tracemalloc.get_traced_memory()[1]
    tracemalloc.stop();return used
x=peak(old);y=peak(new)
record=dict(piece_cases=len(cases),span_cases=150,synthetic=True,literal_bytes=len(cases[6]),
            peak_before=x,peak_after=y,drop_percent=round((1-y/x)*100,1))
print(record)
# Topological order is not required. A smaller rank may only be enabled by a
# larger rank merge. Discard partial work and replay from the original bytes.
a,b,c=97,98,99
ab=terms_rev[b'ab'];abc=terms_rev.setdefault(b'abc',247900);terms[abc]=b'abc'
old.merge={(a,b):(99,ab),(ab,c):(1,abc)}
new.merge={(a<<18)|b:(99<<18)|ab,(ab<<18)|c:(1<<18)|abc}
bad=b'abc'*400
assert new.runs(bad) is None and old.piece(bad)==new.piece(bad)==[abc]*400
record['fallback']=True
Path('lexical.json').write_text(json.dumps(record,indent=2))
