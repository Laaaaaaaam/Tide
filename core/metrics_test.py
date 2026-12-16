"""CPU-only deterministic timing and loopback privacy tests. Not model measurements."""
from metrics import Observe,line
from pathlib import Path
import json,http.client,secrets,threading
from service import Server,MODEL
class Clock:
    value=0
    def tick(self,ms):self.value+=ms*1_000_000
    def __call__(self):return self.value
class Engine:
    name='fixture';context=100;reused=2
    def stream(self,*a,**kw):yield from (1,2,3)
    def reset(self):pass
class Codec:
    def chat(self,msgs):return [10,20,30]
    def pieces(self,source):
        for tok in source:yield 'x'
def fake_timing():
    clock=Clock();obs=Observe(Engine(),clock)
    clock.tick(5)
    def source():
        for ms,t in [(11,99),(20,89),(25,91)]:clock.tick(ms);yield t
        clock.tick(4)
    for token in obs.tokens(source()):clock.tick(100) # simulated client wait
    d=obs.finish(7)
    assert d['first_model_ms']==11 and d['first_token_ms']==16
    assert d['decode_ms']==45 and d['decode_tokens']==2 and d['decode_tokens_per_s']==44.444
    assert d['terminal_ms']==4 and d['wall_ms']==365 and d['overall_tokens_per_s']==8.219
    assert d['generated_tokens']==3 and d['new_input_tokens']==5
    for size in (0,1):
        obs=Observe(Engine(),clock)
        list(obs.tokens(range(size)));out=obs.finish(4)
        assert out['decode_tokens_per_s'] is None and out['decode_tokens']==0 and line(out)
    obs=Observe(Engine(),clock);cursor=obs.tokens(source());next(cursor);cursor.close()
    assert obs.finish(4)['terminal_ms'] is None
def split_work():
    from collections import defaultdict
    class Counters(Engine):
        def __init__(self):self.totals=defaultdict(int,requests=15,bytes_uploaded=20<<20)
        def stats(self):return self.totals.copy()
        def lines(self):
            self.totals.update(requests=272,expert_bands=225,hits=125,bytes_uploaded=35<<20,wide_inputs=8)
            self.totals.update(audit_enabled=1,study_rows=32,study_0=525,study_256=478,study_1024=278,study_2520=200)
            yield 5
            self.totals.update(requests=300,expert_bands=240,hits=135,bytes_uploaded=37<<20,
                               scalar_layers=2,ahead_layers=2,ahead_ready=10,ahead_full=1,ahead_mixed=1,
                               resident_first=1,dispatch_skipped=320,directory_bytes=40960)
            yield 6
            self.totals.update(bytes_uploaded=38<<20)
    e=Counters();obs=Observe(e)
    assert list(obs.tokens(e.lines()))==[5,6]
    data=obs.finish(12)
    a,b=data['through_first'],data['after_first']
    assert a['bytes_uploaded']==15<<20 and b['bytes_uploaded']==3<<20
    assert a['wide_inputs']==8 and b['wide_inputs']==0 and b['resident_fraction']==round(10/15,6)
    assert all(data['work'][k]==a[k]+b[k] for k in a if k!='resident_fraction')
    assert '18.0 MiB' in line(data) and '15.0 /' in line(data)
    assert data['cold_study']==dict(rows_since_reset=32,slots=[0,256,1024,2520],admissions=[525,478,278,200])
    assert '525/478/278/200' in line(data)
    assert a['ahead_layers']==0 and b['ahead_ready']==10 and b['ahead_full']==1
    assert data['state']['directory_bytes']==40960 and '320 B' in line(data)
    obs=Observe(e);assert not list(obs.tokens([]))
    data=obs.finish(12)
    assert 'through_first' not in data and 'after_first' not in data and '0.0 MiB' in line(data)
def api(on):
    key=secrets.token_urlsafe(32);private='synthetic_private_sentinel'
    with Server(0,key,Engine(),Codec(),metrics=on) as app:
        t=threading.Thread(target=app.serve_forever,args=(.03,),daemon=True);t.start()
        def visit(code=200,auth=True,post=False,stream=False):
            conn=http.client.HTTPConnection(*app.server_address,timeout=4)
            body=dict(model=MODEL,messages=[dict(role='user',content=private)],max_tokens=8,stream=stream)
            headers={'Content-Type':'application/json'}
            if auth:headers['Authorization']='Bearer '+key
            try:
                conn.request('POST' if post else 'GET','/v1/chat/completions' if post else '/v1/tide/metrics',
                             json.dumps(body).encode() if post else None,headers)
                r=conn.getresponse();text=r.read().decode('utf8')
                assert r.status==code and private not in text and key not in text
                assert r.getheader('Cache-Control')=='no-store'
                return text if stream else json.loads(text)
            finally:conn.close()
        try:
            visit(401,False)
            if not on:visit(404);return
            assert visit()['last'] is None
            for n in [1,2]:
                stream=n==2;visit(post=True,stream=stream)
                with app.lane:pass
                summary=visit();entry=summary['last']
                assert summary['completed']==n and not summary['busy']
                assert entry['prompt_tokens']==entry['generated_tokens']==3
                assert entry['reused_tokens']==entry['decode_tokens']==2
                assert not any(type(x) is str for x in entry.values())
        finally:app.shutdown();t.join()
if __name__=='__main__':
    fake_timing();split_work();api(False);api(True)
    checks=dict(fixture_only=True,client_wait_excluded=True,zero_one_no_rate=True,auth=True,
                work_split=True,study_separate=True,opt_in=True,ordinary=True,stream=True,no_content=True)
    print(checks);Path('meter.json').write_text(json.dumps(checks,indent=2))
