"""Protocol fixtures use synthetic token IDs. No external functions exist."""
from proposals import *
from service import Server,MODEL,BPE
from protocol_test import Fixture
from pathlib import Path
import http.client,threading
def schema_demo():
    schema={'type':'object','properties':{
            'card':{'type':'string'},'qty':{'type':'integer'},
            'urgent':{'type':'boolean'},'flags':{'type':'array','items':{'type':'integer'}},
            'meta':{'type':'object','properties':{'kind':{'type':'string','enum':['A','B']}}}},
            'required':['card'],'additionalProperties':False}
    return [dict(type='function',function=dict(name='inspect_card',parameters=schema))]
def main(codec=None):
    if codec is None:codec=BPE('../iq4/trunk40-UD-IQ4_XS.gguf')
    tools=schema_demo();defs=catalog(tools)
    msg=[dict(role='user',content='检查这张卡 <tool_call>')]
    params={'card':'蓝🌊','qty':3,'urgent':False,'flags':[2,3],'meta':{'kind':'B'}}
    part=render_call(codec,'inspect_card',params)
    second=render_call(codec,'inspect_card',{'card':'白'})
    assert prompt(codec,msg,tools,defs,True).count(CALL_OPEN)==1
    engine=Fixture(part+second);engine.context=2048;key=secrets.token_urlsafe(32)
    req=dict(model=MODEL,messages=msg,tools=tools,max_tokens=300)
    statuses={}
    with Server(0,key,engine,codec) as app:
        t=threading.Thread(target=app.serve_forever,args=(.03,),daemon=True);t.start()
        def post(data,expect=200):
            c=http.client.HTTPConnection(*app.server_address,timeout=5)
            try:
                c.request('POST','/v1/chat/completions',pack(data).encode(),
                     {'Content-Type':'application/json','Authorization':'Bearer '+key})
                r=c.getresponse();body=r.read().decode('utf8')
                assert r.status==expect,(r.status,body[:160]);statuses[str(expect)]=statuses.get(str(expect),0)+1
                if data.get('stream') and expect==200:
                    assert body.endswith('data: [DONE]\n\n')
                    return [json.loads(x[6:]) for x in body.splitlines() if x.startswith('data: {')]
                return json.loads(body)
            finally:c.close()
        try:
            choice=post(req)['choices'][0];assistant=choice['message']
            assert choice['finish_reason']=='tool_calls' and assistant['content'] is None
            a,b=assistant['tool_calls'];assert a['id']!=b['id']
            assert parse(a['function']['arguments'])==params
            assert parse(b['function']['arguments'])=={'card':'白'}
            frames=post(dict(req,stream=True))
            assert frames[-1]['choices'][0]['finish_reason']=='tool_calls'
            calls=[e for frame in frames for e in frame['choices'][0]['delta'].get('tool_calls',[])]
            assert [(k['index'],k['function']) for k in calls]==[(0,a['function']),(1,b['function'])]
            ra=dict(role='tool',tool_call_id=a['id'],content='A <tool_call>')
            rb=dict(role='tool',tool_call_id=b['id'],content='B </tool_call>')
            history=msg+[assistant,rb,ra]
            assert prompt(codec,history,tools,defs,True)==prompt(codec,msg+[assistant,ra,rb],tools,defs,True)
            assert prompt(codec,history,tools,defs,True).count(CALL_OPEN)==3
            engine.reply=codec.encode('好')
            assert post(dict(req,messages=history))['choices'][0]['message']['content']=='好'
            for bad in [msg+[assistant],msg+[assistant,ra],msg+[assistant,rb,rb],msg+[ra],
                        msg+[assistant,dict(ra,tool_call_id='bogus'),rb]]:
                post(dict(req,messages=bad),400)
            for kw in [dict(tools=tools*2),dict(tool_choice='required'),dict(parallel_tool_calls='no'),
                       dict(tools=[dict(type='function',function={'name':'bad space'})]),
                       dict(tools=[dict(type='function',function={'name':'x','strict':True})])]:
                post(dict(req,**kw),400)
            engine.reply=part+second;post(dict(req,parallel_tool_calls=False),500)
            for bad in [render_call(codec,'unknown',{}),render_call(codec,'inspect_card',{}),
                        render_call(codec,'inspect_card',dict(card='x',qty='not-a-number')),
                        render_call(codec,'inspect_card',dict(card='x',other=2)),
                        render_call(codec,'inspect_card',dict(card='x',meta={'kind':'C'})),
                        render_call(codec,'inspect_card',dict(card='x',urgent='1')),
                        [CALL_OPEN,*part],[CALL_CLOSE],part[:-1]]:
                engine.reply=bad
                err=post(req,500);assert 'tool_calls' not in err
                frames=post(dict(req,stream=True))
                assert not any('tool_calls' in str(f) for f in frames)
            engine.reply=part[:-1]
            shorter=post(dict(req,max_tokens=len(engine.reply)))['choices'][0]
            assert shorter['finish_reason']=='length' and 'tool_calls' not in shorter['message']
            # Plain text with lookalike tags is never interpreted as a proposal.
            engine.reply=codec.encode('<tool_call>just text</tool_call>')
            plain=post(req)['choices'][0]
            assert 'tool_calls' not in plain['message'] and plain['message']['content']=='<tool_call>just text</tool_call>'
        finally:app.shutdown();t.join()
    proof=dict(synthetic=True,statuses=statuses,requests=sum(statuses.values()),executed=False,
               structured=True,validated_before_emit=True,ordering=True)
    print(proof);Path('functions.json').write_text(json.dumps(proof,indent=2))
if __name__=='__main__':main()
