"""Qwen4 Byte BPE. User text never passes through control-token recognition."""
from pathlib import Path
import struct,mmap,os,unicodedata,heapq,codecs
from contextlib import contextmanager
import re
from array import array
TOKEN_BITS=18
TOKEN_MASK=(1<<TOKEN_BITS)-1
@contextmanager
def read_vocab(path):
    """Yield a bounded metadata view. No full token/merge lists are retained.

    The directory may place the merge array before the vocabulary. Index
    their ranges first; at most one decoded spelling is live per iterator.
    """
    length=struct.Struct('<Q')
    with open(path,'rb') as file:
        limit=min(os.fstat(file.fileno()).st_size,128<<20)
        if limit<24:raise ValueError('truncated tokenizer header')
        with mmap.mmap(file.fileno(),limit,access=mmap.ACCESS_READ) as source:
            pos=0
            def span(n):
                nonlocal pos
                if n>limit-pos:raise ValueError('invalid tokenizer length')
                start=pos;pos+=n
                return start
            def item(fmt):
                layout=struct.Struct('<'+fmt)
                return layout.unpack_from(source,span(layout.size))
            def skip_string():
                size=length.unpack_from(source,span(8))[0]
                if size>8<<20:raise ValueError('bad metadata string length')
                return span(size)
            def label():
                start=skip_string()
                if pos-start>512:raise ValueError('oversized tokenizer label')
                return source[start:pos]
            magic,v,nt,nk=item('4sIQQ')
            if magic!=b'GGUF' or v!=3 or nk>8192 or nt>8192:raise ValueError('bad tokenizer header')
            sizes=(1,1,2,2,4,4,4,1,None,None,8,8,8)
            tables={};seen=set()
            lengths={b'tokenizer.ggml.tokens':248320,b'tokenizer.ggml.merges':247587}
            labels={b'tokenizer.ggml.model':b'gpt2',b'tokenizer.ggml.pre':b'qwen4'}
            for _ in range(nk):
                key=label();kind,=item('I');n=1
                if key in seen:raise ValueError('duplicate tokenizer key')
                seen.add(key)
                array=kind==9
                if array:kind,n=item('IQ')
                if kind>=len(sizes) or kind==9 or n>1000000:raise ValueError('tokenizer metadata')
                if key in labels:
                    if kind!=8 or array or label()!=labels[key]:raise ValueError('not Qwen4 byte BPE')
                elif key in lengths:
                    if kind!=8 or not array or n!=lengths[key]:raise ValueError('incompatible vocabulary')
                    start=pos
                    for i in range(n):skip_string()
                    tables[key]=(start,pos)
                elif kind==8:
                    for i in range(n):skip_string()
                else:span(n*sizes[kind])
            if not (labels.keys()|lengths.keys())<=seen:raise ValueError('incomplete tokenizer')
            def spellings(key):
                cursor,end=tables[key]
                for _ in range(lengths[key]):
                    size=length.unpack_from(source,cursor)[0];cursor+=8
                    if size>65536 or size>end-cursor:raise ValueError('invalid token spelling')
                    yield source[cursor:cursor+size].decode('utf8')
                    cursor+=size
                if cursor!=end:raise ValueError('changed vocabulary')
            yield spellings(b'tokenizer.ggml.tokens'),spellings(b'tokenizer.ggml.merges')

IM_START,IM_END,END=248045,248046,248044
THINK_OPEN,THINK_CLOSE=248068,248069
CALL_OPEN,CALL_CLOSE=248058,248059
def symbols():
    direct=set(range(33,127))|set(range(161,173))|set(range(174,256))
    out={chr(b):b for b in direct}
    for i,b in enumerate(sorted(set(range(256))-direct)):out[chr(256+i)]=b
    return out
def spans(text):
    """Byte-level pretokenization without platform locale or a regex dependency."""
    n=len(text);i=0
    # Unicode White_Space excludes ASCII information separators.
    category=bytearray(ord(unicodedata.category(c)[0]) for c in text)
    space=bytearray(v.isspace() and v not in '\x1c\x1d\x1e\x1f' for v in text)
    while i<n:
        a=i
        if text[i]=="'":
            m=re.match(r"'(?:[sStTmMdD]|[rR][eE]|[vV][eE]|[lL][lL])",text[i:i+3])
            if m:
                i+=len(m[0]);yield text[a:i];continue
        j=i+int(text[i] not in '\r\n' and category[i] not in b'LN' and i+1<n and category[i+1] in b'LM')
        if category[j] in b'LM':
            i=j+1
            while i<n and category[i] in b'LM':i+=1
        elif category[i]==78:i+=1
        else:
            j=i+int(text[i]==' ')
            if j<n and not space[j] and category[j] not in b'LMN':
                i=j+1
                while i<n and not space[i] and category[i] not in b'LMN':i+=1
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
class BPE:
    def __init__(self,path):
        controls={END:'<|endoftext|>',IM_START:'<|im_start|>',IM_END:'<|im_end|>',
                  CALL_OPEN:'<tool_call>',CALL_CLOSE:'</tool_call>',THINK_OPEN:'<think>',THINK_CLOSE:'</think>'}
        # Unrecognised code points must not become byte aliases. Map invalid
        # Latin-1 values above 255, so strict encoding rejects them.
        table=dict.fromkeys(range(256),256)
        table.update((ord(c),b) for c,b in symbols().items())
        def fold(s):
            if not s:raise ValueError('empty token')
            return s.translate(table).encode('latin-1')
        self.terms=[];self.lookup={};self.merge={}
        with read_vocab(path) as (vocab,merges):
            for tid,spelling in enumerate(vocab):
                if tid<END:
                    term=fold(spelling)
                    self.terms.append(term);self.lookup[term]=tid
                elif tid in controls and spelling!=controls[tid]:raise ValueError('control token mismatch')
            if len(self.lookup)!=END:raise ValueError('duplicate terms')
            self.first=[self.lookup[bytes([v])] for v in range(256)]
            for rank,pair in enumerate(merges):
                a,b=pair.split(' ');left,right=fold(a),fold(b)
                code=(self.lookup[left]<<TOKEN_BITS)|self.lookup[right]
                self.merge[code]=(rank<<TOKEN_BITS)|self.lookup[left+right]
            if len(self.merge)!=247587:raise ValueError('duplicate BPE merge')
    def runs(self,data):
        """Batch equal-rank offers in source order. Fall back for non-topological ranks."""
        n=len(data)
        ids=array('i',map(self.first.__getitem__,data));left=array('i',range(-1,n-1))
        terms=self.terms;find=self.merge.get
        todo={};ranks=[];scrambled=set()
        def add(i,after):
            j=i+len(terms[ids[i]])
            if j>=n:return True
            code=find((ids[i]<<TOKEN_BITS)|ids[j])
            if code is None:return True
            rank=code>>TOKEN_BITS
            if rank<=after:return False
            seq=todo.get(rank)
            if seq is None:
                seq=todo[rank]=array('I',[i])
                heapq.heappush(ranks,rank)
            else:
                if seq[-1]>i:scrambled.add(rank)
                seq.append(i)
            return True
        for i in range(n-1):add(i,-1)
        while ranks:
            rank=heapq.heappop(ranks);seq=todo.pop(rank)
            for i in (sorted(seq) if rank in scrambled else seq):
                if ids[i]<0:continue
                j=i+len(terms[ids[i]])
                if j>=n:continue
                merge=find((ids[i]<<TOKEN_BITS)|ids[j])
                if merge is None or merge>>TOKEN_BITS!=rank:continue
                ids[i]=merge&TOKEN_MASK;ids[j]=-1
                k=i+len(terms[ids[i]])
                if k<n:left[k]=i
                if left[i]>=0 and not add(left[i],rank):return None
                if not add(i,rank):return None
        return [token for token in ids if token>=0]
    def piece(self,data):
        """Packed priority tickets; stale pairs are checked against live neighbors.
        A token's byte length is also its next surviving source offset. Therefore
        only left links are needed and no heap entry owns a tuple of token IDs.
        """
        whole=self.lookup.get(data)
        if whole is not None:return [whole]
        n=len(data)
        if not n:return []
        if n>0x7fffffff:raise ValueError('byte span too long')
        if n>=512:
            grouped=self.runs(data)
            if grouped is not None:return grouped
        if n<512:
            ids=[self.first[x] for x in data];left=list(range(-1,n-1))
        else:
            ids=array('i',map(self.first.__getitem__,data));left=array('i',range(-1,n-1))
        bits=(n-1).bit_length();mask=(1<<bits)-1
        terms=self.terms;find=self.merge.get;pending=[]
        for i in range(n-1):
            merge=find((ids[i]<<TOKEN_BITS)|ids[i+1])
            if merge is not None:pending.append(((merge>>TOKEN_BITS)<<bits)|i)
        heapq.heapify(pending)
        def offer(i):
            if i<0 or ids[i]<0:return
            j=i+len(terms[ids[i]])
            if j>=n:return
            merge=find((ids[i]<<TOKEN_BITS)|ids[j])
            if merge is not None:heapq.heappush(pending,((merge>>TOKEN_BITS)<<bits)|i)
        while pending:
            ticket=heapq.heappop(pending);i=ticket&mask
            if ids[i]<0:continue
            j=i+len(terms[ids[i]])
            if j>=n:continue
            merge=find((ids[i]<<TOKEN_BITS)|ids[j])
            if merge is None or merge>>TOKEN_BITS!=ticket>>bits:continue
            ids[i]=merge&TOKEN_MASK;ids[j]=-1
            k=i+len(terms[ids[i]])
            if k<n:left[k]=i
            offer(left[i]);offer(i)
        return [token for token in ids if token>=0]
    def encode(self,text):
        return [i for part in spans(text) for i in self.piece(part.encode('utf8'))]
    def chat(self,messages):
        # Fixed non-thinking, text-only mode. Only this formatter emits controls.
        out=[IM_START,*self.encode('system\nReasoning effort is set to off.'),IM_END,198]
        for msg in messages:
            role=msg['role'];content=msg['content']
            if role not in ('system','developer','user','assistant') or type(content)!=str:
                raise ValueError('text roles only')
            out.extend((IM_START,*self.encode(role+'\n')))
            if role=='assistant':
                out.extend((THINK_OPEN,THINK_CLOSE));content=content.strip()
            out.extend(self.encode(content));out.extend((IM_END,198))
        out.extend((IM_START,*self.encode('assistant\n'),THINK_OPEN,THINK_CLOSE))
        return out
    def decode(self,ids):
        return b''.join(self.terms[t] for t in ids if 0<=t<END).decode('utf8',errors='replace')
    def pieces(self,ids):
        dec=codecs.getincrementaldecoder('utf-8')('replace')
        for t in ids:
            if 0<=t<END:b=dec.decode(self.terms[t],False)
            else:b=''
            yield b
        rem=dec.decode(b'',True)
        if rem:yield rem