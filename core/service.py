"""Tide Core local-only, single-lane text completions with optional SSE and prefix reuse."""
from __future__ import annotations
import argparse, secrets, time, os, sys, json, threading, hmac, socket, select, re
from http.server import BaseHTTPRequestHandler,HTTPServer
from socketserver import ThreadingMixIn
from pathlib import Path
from native import Native, ROOT, sources
from bpe import BPE,IM_START
import proposals
from metrics import Last,Observe
MODEL='tide-qwen4-35b-a3b-ud-iq4-xs'
MAX_BODY=1<<18
def require(condition,reason):
    if not condition:raise ValueError(reason)
def object_check(items):
    obj=dict(items)
    require(len(items)==len(obj),'duplicate key')
    return obj
def parse(raw,chat,codec,context,default_depth):
    obj=json.loads(raw.decode('utf8'),object_pairs_hook=object_check,parse_constant=proposals.reject)
    require(type(obj) is dict,'expected a JSON object')
    keys={'model','temperature','stream','stream_options','n','stop','max_tokens','max_completion_tokens',
          'tide_mtp_depth','tide_cache','messages' if chat else 'prompt'}
    if chat:keys.update(('tools','tool_choice','parallel_tool_calls'))
    require(not (set(obj)-keys),'unsupported option')
    require(obj.get('model')==MODEL,'unknown model')
    require(type(obj.get('temperature',0)) in (float,int) and obj.get('temperature',0)==0,'greedy only: use temperature=0')
    require(type(obj.get('n',1)) is int and obj.get('n',1)==1,'one completion only')
    require('max_tokens' not in obj or 'max_completion_tokens' not in obj,'duplicate limit')
    maximum=obj.get('max_tokens',obj.get('max_completion_tokens',min(256,context)))
    require(type(maximum) is int and 1<=maximum<=context,'invalid max_tokens')
    stream=obj.get('stream',False);opts=obj.get('stream_options',{})
    require(type(stream) is bool and type(opts) is dict and set(opts)<={'include_usage'} and
            type(opts.get('include_usage',False)) is bool,'invalid stream options')
    stops=obj.get('stop',[])
    if isinstance(stops,str):stops=[stops]
    require(type(stops) is list and len(stops)<=4 and all(type(x) is str and 0<len(x)<=256 for x in stops),'invalid stop')
    for s in stops:s.encode('utf8')
    depth=obj.get('tide_mtp_depth',default_depth)
    require(type(depth) is int and 0<=depth<=(4 if default_depth else 0),'invalid or inactive MTP depth')
    reuse=obj.get('tide_cache',True);require(type(reuse) is bool,'invalid cache flag')
    gate=None
    if chat:
        history=obj.get('messages')
        require(type(history) is list and 0<len(history)<=512,'invalid messages')
        parallel=obj.get('parallel_tool_calls',True);mode=obj.get('tool_choice','auto')
        require(type(parallel) is bool and mode in ('auto','none'),'unsupported tool mode')
        tools=obj.get('tools',[]);defs=proposals.catalog(tools)
        if defs and mode=='auto':
            prompt=proposals.prompt(codec,history,tools,defs,parallel)
            gate=proposals.Proposals(codec,defs,parallel)
        else:
            for msg in history:
                require(type(msg) is dict and set(msg)=={'role','content'} and type(msg['content']) is str,'text messages only')
            prompt=codec.chat(history)
        starts=[i for i,t in enumerate(prompt) if t==IM_START]
        anchor=starts[-2] if len(starts)>=2 else 0
    else:
        require(type(obj.get('prompt')) is str and obj['prompt'],'text prompt required')
        prompt=codec.encode(obj['prompt']);anchor=0
    require(len(prompt)+maximum-1<=context,'requested output exceeds context')
    return prompt,maximum,depth,reuse,anchor,stops,stream,opts.get('include_usage',False),gate

class Cut:
    """Bounded online stop matcher. The longest unresolved suffix stays private."""
    def __init__(self,stops):
        self.pending='';self.done=False;self.state=0
        self.trie=[{}];self.failure=[0];self.length=[0];self.final=[0]
        for marker in stops:
            state=0
            for ch in marker:
                nxt=self.trie[state].get(ch)
                if nxt is None:
                    nxt=len(self.trie)
                    self.trie[state][ch]=nxt
                    self.trie.append({});self.failure.append(0)
                    self.length.append(self.length[state]+1);self.final.append(0)
                state=nxt
            self.final[state]=len(marker)
        # Breadth-first so every suffix link is final before its children.
        queue=list(self.trie[0].values())
        for parent in queue:
            for ch,kid in self.trie[parent].items():
                x=self.failure[parent]
                while x and ch not in self.trie[x]:x=self.failure[x]
                x=self.trie[x].get(ch,0)
                self.failure[kid]=x
                self.final[kid]=max(self.final[kid],self.final[x])
                queue.append(kid)
    def push(self,text):
        if self.done:return ''
        if len(self.trie)==1:return text
        state=self.state
        material=self.pending+text
        best=len(material)
        for end,ch in enumerate(text,len(self.pending)+1):
            while state and ch not in self.trie[state]:state=self.failure[state]
            state=self.trie[state].get(ch,0)
            if self.final[state]:best=min(best,end-self.final[state])
        if best<len(material):
            self.done=True;self.pending='';self.state=0
            return material[:best]
        self.state=state
        stable=len(material)-self.length[state]
        self.pending=material[stable:]
        return material[:stable]
    def finish(self):
        tail=self.pending;self.pending='';self.state=0;return tail

class Server(ThreadingMixIn,HTTPServer):
    daemon_threads=False
    block_on_close=True
    allow_reuse_address=False
    request_queue_size=6
    def __init__(self,port,token,model,codec,depth=0,metrics=False):
        require(type(port) is int and (port==0 or 1024<=port<=65535),'invalid port')
        require(type(token) is str and re.fullmatch('[A-Za-z0-9._-]{24,160}',token),'invalid API key')
        self.expected=('Bearer '+token).encode('ascii')
        self.engine=model;self.codec=codec;self.depth=depth
        self.metrics=Last() if metrics else None
        self.lane=threading.Lock();self.clients=threading.BoundedSemaphore(6)
        self.stopping=threading.Event()
        super().__init__(('127.0.0.1',port),Handler)
    def server_bind(self):
        if hasattr(socket,'SO_EXCLUSIVEADDRUSE'):
            self.socket.setsockopt(socket.SOL_SOCKET,socket.SO_EXCLUSIVEADDRUSE,1)
        # No hostname resolution. This server never creates outbound connections.
        self.socket.bind(self.server_address)
        self.server_address=self.socket.getsockname()
        self.server_name,self.server_port=self.server_address
    def process_request(self,request,client_address):
        if not self.clients.acquire(False):self.shutdown_request(request);return
        try:super().process_request(request,client_address)
        except BaseException:self.clients.release();raise
    def process_request_thread(self,*args):
        try:super().process_request_thread(*args)
        finally:self.clients.release()
    def handle_error(self,*args):pass
    def server_close(self):
        self.stopping.set();super().server_close()

class Handler(BaseHTTPRequestHandler):
    server_version='TideCore';sys_version=''
    protocol_version='HTTP/1.1'
    def log_message(self,*args):pass
    def setup(self):
        self.request.settimeout(10);super().setup()
    def headers_for(self,status,mime,length=None):
        self.close_connection=True
        self.send_response(status);self.send_header('Content-Type',mime)
        self.send_header('Cache-Control','no-store')
        self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('Connection','close')
        if length is not None:self.send_header('Content-Length',str(length))
        self.end_headers()
    def json(self,status,value):
        data=json.dumps(value,ensure_ascii=False,separators=(',',':')).encode('utf8')
        self.headers_for(status,'application/json; charset=utf-8',len(data));self.wfile.write(data)
    def error(self,n,text):
        self.json(n,{'error':{'message':text,'type':'request_error' if n<500 else 'engine_error','code':n}})
    def send_error(self,code,message=None,explain=None):self.error(code,'request refused')
    def handle_expect_100(self):self.error(417,'expectation not supported');return False
    def admit(self):
        if self.headers.get_all('Host')!=['127.0.0.1:'+str(self.server.server_port)] or 'Origin' in self.headers:
            self.error(403,'loopback only');return False
        auth=self.headers.get_all('Authorization') or []
        if len(auth)!=1 or not hmac.compare_digest(auth[0].encode('latin-1'),self.server.expected):
            self.error(401,'unauthorized');return False
        return True
    def do_GET(self):
        if not self.admit():return
        if self.path=='/v1/models':
            self.json(200,{'object':'list','data':[{'id':MODEL,'object':'model','owned_by':'local',
                      'created':0,'context_length':self.server.engine.context}]})
        elif self.path=='/v1/tide/metrics' and self.server.metrics is not None:
            self.json(200,dict(busy=self.server.lane.locked(),**self.server.metrics.read()))
        elif self.path=='/health':
            self.json(200,{'status':'busy' if self.server.lane.locked() else 'ready','backend':self.server.engine.name})
        else:self.error(404,'unknown path')
    def sse(self,obj):
        data='[DONE]' if obj is None else json.dumps(obj,ensure_ascii=False,separators=(',',':'))
        self.wfile.write(('data: '+data+'\n\n').encode('utf8'));self.wfile.flush()
    def cancelled(self):
        if self.server.stopping.is_set():return True
        # A client which supplied the full body but abandoned a long prefill frees the lane.
        try:
            if select.select([self.connection],[],[],0)[0]:
                return not self.connection.recv(1,socket.MSG_PEEK)
        except OSError:return True
        return False
    def do_POST(self):
        if not self.admit():return
        if self.path not in ('/v1/completions','/v1/chat/completions'):self.error(404,'unknown path');return
        if self.headers.get_content_type()!='application/json':self.error(415,'JSON required');return
        sizes=self.headers.get_all('Content-Length') or []
        if 'Transfer-Encoding' in self.headers or len(sizes)!=1 or not re.fullmatch('[0-9]{1,8}',sizes[0]):
            self.error(400,'invalid request framing');return
        n=int(sizes[0])
        if not 0<n<=MAX_BODY:self.error(413,'request size');return
        raw=self.rfile.read(n)
        if len(raw)!=n:self.error(400,'incomplete request');return
        if not self.server.lane.acquire(False):self.error(429,'model already generating');return
        self.streaming=False
        try:
            self.measure=Observe(self.server.engine) if self.server.metrics else None
            chat=self.path=='/v1/chat/completions'
            try:args=parse(raw,chat,self.server.codec,self.server.engine.context,self.server.depth)
            except (TypeError,ValueError,RecursionError,OverflowError):
                self.error(400,'invalid arguments; use text messages and greedy decoding within the context limit');return
            self.complete(chat,*args)
        except (ConnectionError,TimeoutError):pass
        except Exception:
            try:self.server.engine.reset()
            except Exception:self.server.stopping.set()
            if self.streaming:self.sse({'error':{'message':'generation failed'}});self.sse(None)
            else:self.error(500,'generation failed')
        finally:self.server.lane.release()
    def complete(self,chat,prompt,limit,depth,reuse,anchor,stops,stream,with_usage,gate):
        engine=self.server.engine
        task=('chatcmpl-' if chat else 'cmpl-')+secrets.token_hex(9)
        kind=('chat.completion.chunk' if stream else 'chat.completion') if chat else 'text_completion'
        base=dict(id=task,created=int(time.time()),object=kind,model=MODEL)
        def event(content='',reason=None,role=False):
            if chat:body={'delta':{'role':'assistant'} if role else {'content':content} if content else {}}
            else:body={'text':content}
            self.sse(dict(**base,choices=[dict(index=0,finish_reason=reason,**body)]))
        if stream:
            self.streaming=True;self.headers_for(200,'text/event-stream; charset=utf-8')
            if chat:event(role=True)
        count=0; fragments=[];cut=Cut(stops)
        def tokens():
            nonlocal count
            source=engine.stream(prompt,limit,depth,cancel=self.cancelled,reuse=reuse,anchor=anchor,adaptive=True)
            if self.measure:source=self.measure.tokens(source)
            for tok in source:
                count+=1
                if gate is None or gate.visible(tok):yield tok
        def send(x):
            if not x:return
            if stream:event(content=x)
            else:fragments.append(x)
        for piece in self.server.codec.pieces(tokens()):
            send(cut.push(piece))
            if cut.done:break
        if self.cancelled():return
        send(cut.finish())
        calls=gate.finish(count==limit) if gate and not cut.done else []
        reason='tool_calls' if calls else ('stop' if cut.done or count<limit else 'length')
        usage=dict(prompt_tokens=len(prompt),completion_tokens=count,total_tokens=len(prompt)+count,
                   prompt_tokens_details={'cached_tokens':engine.reused})
        summary=self.measure.finish(len(prompt)) if self.measure else None
        if stream:
            if calls:
                delta={'tool_calls':[dict(index=i,**value) for i,value in enumerate(calls)]}
                self.sse(dict(**base,choices=[dict(index=0,finish_reason=None,delta=delta)]))
            event(reason=reason)
            if with_usage:self.sse(dict(**base,choices=[],usage=usage))
            self.sse(None)
        else:
            value=''.join(fragments)
            body={'message':{'role':'assistant','content':value}} if chat else {'text':value}
            if calls:body['message'].update(content=value or None,tool_calls=calls)
            self.json(200,dict(**base,choices=[dict(index=0,finish_reason=reason,**body)],usage=usage))
        if summary:self.server.metrics.publish(summary)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--weights',type=Path,default=ROOT.parent/'iq4')
    ap.add_argument('--metrics',action='store_true',help='serve only the most recent timing summary at /v1/tide/metrics')
    ap.add_argument('--port',type=int,default=48745)
    ap.add_argument('--ctx',type=int,default=2048)
    ap.add_argument('--cache',type=int,default=-1,help='resident expert budget, MiB, -1=auto')
    ap.add_argument('--host-cache',type=int,default=-1,help='secondary host cache MiB, -1=auto')
    ap.add_argument('--supply-lanes',type=int,choices=[1,2],default=2)
    ap.add_argument('--policy',choices=('legacy','settled','recent','auto'),default='auto')
    ap.add_argument('--prefetch-first',action='store_true')
    ap.add_argument('--resident-first',action='store_true',help='issue hot experts before CPU routing in scalar decode')
    ap.add_argument('--single-stream',action='store_true',help='do not overlap ready experts and weight copies')
    ap.add_argument('--kv-local-tokens',type=int,default=32768,help='minimum GPU KV span before optional host mapping')
    ap.add_argument('--kv-host-mib',type=int,default=0,help='mapped host KV byte budget in MiB (0 disables)')
    ap.add_argument('--study-cache',action='store_true',help='simulate four cold GPU cache sizes with integer IDs only; report with --metrics')
    ap.add_argument('--host-stage',choices=('off','spread','sweep'),default='off',help='temporarily use empty pinned cache slots as staging')
    ap.add_argument('--prefill',type=int,choices=(1,4,8),default=4,help='maximum number of input rows per tile')
    ap.add_argument('--learn-prefix',action='store_true',help='learn an exact token boundary for edited long prompts')
    ap.add_argument('--separate-projections',action='store_true',help='use the reference projection kernels')
    ap.add_argument('--shipping',type=int,choices=(0,2,4,8),default=0,help='expert dispatch segment width (0 keeps reference path)')
    ap.add_argument('--lookup',type=int,choices=range(4),default=0,help='context-only proposal depth (off by default)')
    ap.add_argument('--mtp',type=int,choices=range(5),default=0,help='speculation length, default off')
    opt=ap.parse_args()
    if opt.single_stream and opt.resident_first:ap.error('--resident-first requires overlapping streams')
    secret=os.environ.pop('TIDE_API_KEY',None)
    if not secret:
        secret=secrets.token_urlsafe(32)
        print('Session key (shown once; no key file):',secret,flush=True)
    bpe=BPE(sources(opt.weights)[0])
    with Native(opt.weights,opt.ctx,opt.cache,opt.mtp>0,opt.host_cache,opt.supply_lanes,opt.prefetch_first,opt.kv_local_tokens,opt.kv_host_mib) as model:
        model.policy(opt.policy,opt.study_cache);model.lookup_depth(opt.lookup);model.shipping(opt.shipping);model.host_stage(opt.host_stage)
        model.panels(not opt.separate_projections);model.learn_prefix=opt.learn_prefix;model.prefill_width=opt.prefill
        if opt.single_stream:model.overlap(False)
        if opt.resident_first:model.resident_first()
        with Server(opt.port,secret,model,bpe,opt.mtp,opt.metrics) as app:
            print(model.name,'http://127.0.0.1:%d/v1'%app.server_port,MODEL,flush=True)
            print('Local text + function proposals only. No tools executed. Ctrl+C to exit.',flush=True)
            try:
                app.timeout=.5
                while not app.stopping.is_set():app.handle_request()
            except KeyboardInterrupt:pass
if __name__=='__main__':main()