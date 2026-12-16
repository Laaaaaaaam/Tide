"""Qwen4 text function proposals. Never resolve, import or execute a named function."""
from __future__ import annotations
import json, math, re, secrets
from bpe import IM_START,IM_END,END,THINK_OPEN,THINK_CLOSE,CALL_OPEN,CALL_CLOSE
FUNCTION=r'[A-Za-z_][A-Za-z0-9_.-]{0,63}'
IDENT=r'[A-Za-z0-9_.:-]{1,128}'
TYPES={'string','boolean','integer','number','null','object','array'}
MAX_BYTES=32768
def require(ok):
    if not ok:raise ValueError('invalid function protocol')
def plain(s):
    require(type(s) is str);s.encode('utf8');return s
def name(s):
    require(re.fullmatch(FUNCTION,plain(s)));return s
def integer(x):return type(x) is int and -(1<<63)<=x<(1<<63)
def pack(x):
    return json.dumps(x,ensure_ascii=False,separators=(',',':'),allow_nan=False)
def objects(pairs):
    data=dict(pairs);require(len(data)==len(pairs));return data
def reject(_):raise ValueError('non-finite JSON')
def parse(s):
    require(len(plain(s).encode('utf8'))<=MAX_BYTES)
    return json.loads(s,object_pairs_hook=objects,parse_constant=reject)
def params(spec):
    return spec.get('parameters',{'type':'object','properties':{}})
def validate(data,spec,depth=0):
    require(depth<=8)
    ty=spec['type']
    if ty=='integer':require(integer(data))
    elif ty=='number':require(integer(data) or (type(data) is float and math.isfinite(data)))
    elif ty=='boolean':require(type(data) is bool)
    elif ty=='null':require(data is None)
    elif ty=='string':plain(data)
    elif ty=='array':
        require(type(data) is list and len(data)<=256)
        for x in data:validate(x,spec['items'],depth+1)
    elif ty=='object':
        props=spec.get('properties',{})
        require(type(data) is dict and set(spec.get('required',[]))<=set(data)<=set(props))
        for k,v in data.items():validate(v,props[k],depth+1)
    else:require(False)
    require('enum' not in spec or data in spec['enum'])
    return data
def schema(spec,depth=0):
    require(depth<=8 and type(spec) is dict and spec.get('type') in TYPES)
    ty=spec['type'];allowed={'description','type','enum'}
    if ty=='object':
        allowed.update(['properties','additionalProperties','required'])
        require(spec.get('additionalProperties',False) is False)
        props=spec.get('properties',{});req=spec.get('required',[])
        require(type(props) is dict and len(props)<=64 and type(req) is list)
        require(len(req)==len(set(req)) and set(req)<=set(props))
        for k,v in props.items():name(k);schema(v,depth+1)
    elif ty=='array':
        allowed.add('items');schema(spec.get('items'),depth+1)
    require(set(spec)<=allowed)
    if 'description' in spec:plain(spec['description'])
    if 'enum' in spec:
        choices=spec['enum'];require(type(choices) is list and 0<len(choices)<=128)
        for x in choices:validate(x,spec)
def catalog(tools):
    require(type(tools) is list and len(tools)<=64)
    result={}
    for item in tools:
        require(type(item) is dict and set(item)=={'type','function'} and item['type']=='function')
        f=item['function'];require(type(f) is dict and set(f)<={'name','description','parameters','strict'})
        key=name(f.get('name'));require(key not in result and f.get('strict',False) is False)
        if 'description' in f:plain(f['description'])
        p=params(f);schema(p);require(p['type']=='object')
        result[key]=p
    return result
def show(value):
    raw=value if type(value) is str else pack(value)
    require(not re.search(r'</?(?:function|parameter|tool_call)(?:[=>]|\s)',raw))
    return raw
def render_call(codec,f,values):
    parts=['\n<function='+f+'>\n']
    for k,value in values.items():
        parts.append('<parameter='+k+'>\n'+show(value)+'\n</parameter>\n')
    parts.append('</function>\n')
    return [CALL_OPEN,*codec.encode(''.join(parts)),CALL_CLOSE]
def prompt(codec,history,tools,defs,parallel):
    # Control markers are injected only by the formatter. All user text and
    # tool results use ordinary byte-level tokens even if they look like tags.
    specs='\n'.join(pack(t).replace('<',r'\u003c').replace('>',r'\u003e') for t in tools)
    lead=('system\nReasoning effort is set to off.\n\n# Tools\n\n'
          'Available function signatures (JSON):\n<tools>\n'+specs+
          '\n</tools>\n\nIf a function is needed, reply in this form'
          +(':' if parallel else ' with at most one call:')+'\n')
    template='\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n'
    out=[IM_START,*codec.encode(lead),CALL_OPEN,*codec.encode(template),CALL_CLOSE,IM_END,198]
    pending=[];seen=set();results={}
    for msg in history:
        require(type(msg) is dict);role=msg.get('role');content=msg.get('content')
        if role=='tool':
            require(set(msg)=={'role','content','tool_call_id'})
            key=plain(msg['tool_call_id']);require(key in pending and key not in results)
            results[key]=plain(content)
            if len(results)==len(pending):
                for ref in pending:
                    out.extend([IM_START,*codec.encode('tool\n'+results[ref]+'\n'),IM_END,198])
                results.clear();pending.clear()
            continue
        require(not pending and role in ('system','developer','user','assistant'))
        out.extend([IM_START,*codec.encode(role+'\n')])
        if role=='assistant':
            require(set(msg)<={'role','content','tool_calls'})
            calls=msg.get('tool_calls',[])
            require(type(calls) is list and len(calls)<=8 and (calls or type(content) is str))
            out.extend([THINK_OPEN,THINK_CLOSE])
            if content is not None:out.extend(codec.encode(plain(content).strip()))
            for call in calls:
                require(type(call) is dict and set(call)=={'type','id','function'} and call['type']=='function')
                key=plain(call['id']);require(re.fullmatch(IDENT,key) and key not in seen)
                f=call['function'];require(type(f) is dict and set(f)=={'name','arguments'})
                keyname=name(f['name']);require(keyname in defs)
                args=f['arguments'];obj=parse(args) if type(args) is str else args
                validate(obj,defs[keyname])
                out.extend(render_call(codec,keyname,obj));pending.append(key);seen.add(key)
        else:
            require(set(msg)=={'role','content'})
            out.extend(codec.encode(plain(content)))
        out.extend([IM_END,198])
    require(not pending and not results)
    out.extend([IM_START,*codec.encode('assistant\n'),THINK_OPEN,THINK_CLOSE])
    return out
def unframe(raw):
    if raw.startswith('\r\n'):raw=raw[2:]
    elif raw.startswith('\n'):raw=raw[1:]
    if raw.endswith('\r\n'):raw=raw[:-2]
    elif raw.endswith('\n'):raw=raw[:-1]
    return raw
def decode_call(blob,defs):
    body=blob.decode('utf8').strip()
    start=re.match('<function=('+FUNCTION+')>',body)
    require(start and body.endswith('</function>'))
    fname=start[1];require(fname in defs)
    spec=defs[fname];props=spec.get('properties',{})
    body=body[start.end():-len('</function>')].strip();args={}
    while body:
        tag=re.match('<parameter=('+FUNCTION+')>',body);require(tag)
        key=tag[1];require(key in props and key not in args)
        end=body.find('</parameter>',tag.end());require(end!=-1)
        value=unframe(body[tag.end():end])
        show(value)
        args[key]=value if props[key]['type']=='string' else parse(value)
        body=body[end+len('</parameter>'):].lstrip()
    validate(args,spec)
    return dict(id='call_'+secrets.token_hex(12),type='function',function=dict(name=fname,arguments=pack(args)))
class Proposals:
    """Buffer structured data until every complete proposal is validated."""
    def __init__(self,codec,defs,parallel):
        self.codec=codec;self.defs=defs;self.limit=8 if parallel else 1
        self.calls=[];self.buf=None;self.size=0
    def visible(self,tok):
        if tok==CALL_OPEN:
            require(self.buf is None and len(self.calls)<self.limit)
            self.buf=bytearray()
        elif tok==CALL_CLOSE:
            require(self.buf is not None)
            self.calls.append(decode_call(self.buf,self.defs));self.buf=None
        elif self.buf is not None:
            require(0<=tok<END)
            data=self.codec.terms[tok];self.size+=len(data);require(self.size<=MAX_BYTES)
            self.buf.extend(data)
        elif self.calls:
            require(0<=tok<END and not self.codec.terms[tok].strip())
        else:return True
        return False
    def finish(self,reached_limit):
        if self.buf is not None:
            require(reached_limit)
            return []
        return self.calls
