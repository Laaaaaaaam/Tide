"""CPU-only protocol checks with a deliberately non-inference byte stream."""
import http.client as cli
import json,threading,secrets,contextlib,itertools
from pathlib import Path
from service import Server,Cut,BPE,MODEL
def nested_stops():
    import random
    rng=random.Random(123881)
    def oracle(stops,parts):
        waiting='';done=False
        for text in parts:
            if done:yield '',True;continue
            frame=waiting+text
            found=[frame.find(s) for s in stops if s in frame]
            if found:
                done=True;waiting=''
                yield frame[:min(found)],True
            else:
                j=max((i for s in stops for i in range(1,min(len(frame)+1,len(s))) if frame.endswith(s[:i])),default=0)
                waiting=frame[len(frame)-j:]
                yield frame[:len(frame)-j],False
        yield waiting,done
    runs=fragments=0
    def check(stops,parts):
        nonlocal runs,fragments
        kernel=Cut(stops)
        reference=list(oracle(stops,parts))
        observed=[(kernel.push(chunk),kernel.done) for chunk in parts]
        observed.append((kernel.finish(),kernel.done))
        assert observed==reference
        runs+=1;fragments+=len(parts)
    for item in [
        (['BC','ABCD'],['A','BCDE']),
        (['ABC','BC','C'],['AB','C']),
        (['aaab','aaaab','ab','bc'],['aaaa','abc']),
        (['x'*255+'a','x'*255+'z'],['x']*300+['ab']),
        (['蓝🌀','蓝🌀','蓝🟦'],['离','蓝','','🌀']),
        ([],['','蓝','','尾'])]:
        check(*item)
    glyphs='aab蓝🌀🟦'
    for _ in range(1800):
        data=''.join(rng.choices(glyphs,k=rng.randrange(90)))
        words=[''.join(rng.choices(glyphs,k=rng.randrange(1,8))) for _ in range(rng.randrange(5))]
        cuts=sorted([0,len(data)]+[rng.randrange(len(data)+1) for i in range(8)])
        parts=[data[i:j] for i,j in zip(cuts,cuts[1:])]
        check(words,parts)
    return {'cases':runs,'fragments':fragments}

class Fixture:
    name='test-only';context=120;reused=0
    def __init__(self,reply):
        self.reply=reply
        self.block=threading.Event();self.resume=threading.Event();self.resume.set()
    def stream(self,*args,**kw):
        self.block.set()
        if not self.resume.wait(4):raise TimeoutError()
        yield from self.reply
    def reset(self):pass
def check(codec=None):
    if codec is None:codec=BPE('../iq4/trunk40-UD-IQ4_XS.gguf')
    title='只需🌊蓝。ABC尾'
    engine=Fixture(codec.encode(title));key=secrets.token_urlsafe(32)
    body=dict(model=MODEL,messages=[{'role':'user','content':'测试'}],stop=['蓝。AB'],max_tokens=20)
    tests=0
    with Server(0,key,engine,codec) as server:
        thread=threading.Thread(target=server.serve_forever,args=(.05,),daemon=True);thread.start()
        def req(method='POST',url='/v1/chat/completions',obj=body,key=key,headers={},expect=200):
            nonlocal tests
            c=cli.HTTPConnection(*server.server_address,timeout=6)
            h={'Content-Type':'application/json','Authorization':'Bearer '+key}
            h.update(headers)
            try:
                c.request(method,url,obj if type(obj)==bytes else json.dumps(obj,ensure_ascii=False).encode(),h)
                r=c.getresponse();data=r.read().decode()
                assert r.status==expect,(r.status,expect,data)
                assert r.getheader('Cache-Control')=='no-store' and r.getheader('Connection')=='close'
                tests+=1
                return data if r.getheader('Content-Type').startswith('text/event') else json.loads(data)
            finally:c.close()
        try:
            assert req('GET','/health')['status']=='ready'
            req('GET','/v1/models',key='bad',expect=401)
            req(headers=dict(Host='random.invalid'),expect=403)
            req(headers=dict(Origin='https://example.invalid'),expect=403)
            req(headers={'Content-Type':'text/plain'},expect=415)
            req(headers={'Transfer-Encoding':'chunked'},expect=400)
            req(obj=b'{"model":"x","model":"y"}',expect=400)
            req(obj=b'[',expect=400);req(obj=b'\x81',expect=400)
            req(obj=b'{}',expect=400)
            req(obj=b' '*262145,expect=413)
            req(url='/v1/unknown',expect=404)
            for kwargs in [dict(stream=1),dict(n=2),dict(max_tokens=True),dict(max_tokens=120),
                           dict(stop=['']),dict(temperature=1),dict(tools=[{}]),dict(tide_mtp_depth=1),
                           dict(messages=[{'role':'user','content':[]}]),dict(messages=[]),dict(model='other')]:
                req(obj=dict(body,**kwargs),expect=400)
            assert req()['choices'][0]['message']['content']=='只需🌊'
            resp=req(obj=dict(body,stream=True,stream_options={'include_usage':True}))
            assert resp.endswith('data: [DONE]\n\n') and '蓝' not in resp and '尾' not in resp
            assert req(url='/v1/completions',obj=dict(model=MODEL,prompt='a',max_tokens=30))['choices'][0]['text']==title
            engine.resume.clear();engine.block.clear()
            result=[]
            t=threading.Thread(target=lambda:result.append(req()))
            t.start()
            assert engine.block.wait(3)
            req(expect=429);assert req('GET','/health')['status']=='busy'
            engine.resume.set();t.join()
            assert result and 'choices' in result[0]
        finally:
            engine.resume.set();server.shutdown();thread.join()
    span_checks=0
    for marker in ['蓝。AB','🌊蓝','ABC','尾','ABC尾x']:
        for i in range(len(title)+1):
            for j in range(i,len(title)+1):
                cut=Cut([marker])
                output=''.join(cut.push(x) for x in [title[:i],title[i:j],title[j:]])+cut.finish()
                assert output==title.split(marker)[0]
                span_checks+=1
    proof=dict(fixture='CPU synthetic bytes, not inference',requests=tests,fragmentations=span_checks,stop_trie=nested_stops())
    print(proof)
    Path('protocol.json').write_text(json.dumps(proof,indent=2))
if __name__=='__main__':check()