"""Thin bindings for a private native instance. All model math stays in tide.dll or libtide.so."""
import ctypes as c
from pathlib import Path
import os,sys,time
from echo import Echo
from waypoint import place
ROOT=Path(__file__).resolve().parent
TOKEN_COUNT=248320
P=c.c_void_p;I=c.c_int;S=c.c_char_p;U=c.c_uint64
KEYS='calls forecasts position planned_bytes capacity_slots resident_slots requests hits admitted evicted bypassed bytes_uploaded shared_in_tile tiles rollbacks discarded verify_rows prefill_rows host_slots host_used host_hits host_inserts host_replaced mapped_fetches worker_jobs prefetch_hints host_wall_ns host_reclaims device_released_mib kv_levels kv_device_bytes kv_host_bytes kv_released_levels expert_bands split_plans early_bands trusted_votes rejected_votes rejected_only policy_id audit_enabled legacy_loads settled_loads recent_loads kv_migrations sampling pilot_done pilot_tokens pilot_legacy pilot_settled pilot_recent kv_only_rows full_history_rows shipping_width shipping_plans shipping_groups shipping_batches early_worker_jobs panels_enabled panel_branches panel_gates panel_launches_saved optional_state_limit_bytes bookmark_bytes journal_bytes released_state_bytes striped_tiles striped_rows wide_calls wide_inputs wide_fallbacks wide_extra_bytes wide_peak_bytes study_rows study_0 study_256 study_1024 study_2520 lift_joins residual_norm_joins expert_joins host_lend_mode host_loans_active host_loaned host_loan_hits host_promotions host_recalls scalar_layers ahead_layers ahead_ready ahead_full ahead_mixed ahead_empty dispatch_bytes dispatch_skipped directory_edits directory_setup_bytes directory_bytes resident_first'.split()
def sources(root,mtp=True):
    r=Path(root)
    raw='Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf'
    source=Path(os.environ.get('TIDE_TRUNK',r/('trunk40-UD-IQ4_XS.gguf' if (r/'trunk40-UD-IQ4_XS.gguf').exists() else raw)))
    table=Path(os.environ.get('TIDE_PLE',r/('ple.gguf' if (r/'ple.gguf').exists() else raw.replace('00001','00002'))))
    aux=Path(os.environ.get('TIDE_DRAFT',r/'mtp-bf16/mtp-q8_0.gguf' if source.name=='trunk40-UD-IQ4_XS.gguf' else source))
    return source,table,aux if mtp else None
def native_lib():
    target=os.environ.get('TIDE_NATIVE_BACKEND','cuda')
    if target not in ('cuda','gfx1100','gfx1201','gfx1030','gfx942'):raise ValueError('unsupported backend')
    suffix='' if target=='cuda' else '-'+target
    file=('tide'+suffix+'.dll' if os.name=='nt' else 'libtide'+suffix+'.so')
    handle=None
    if os.name=='nt' and suffix and os.environ.get('HIP_PATH'):
        handle=os.add_dll_directory(str(Path(os.environ['HIP_PATH'])/'bin'))
    try:lib=c.CDLL(str(ROOT/'out'/file))
    finally:
        if handle:handle.close()
    funcs=dict(error=(S,),version=(S,),mass=(c.c_float,P),open=(P,S,S,S,I,I),create=(P,S,S,S,I,I,I,I,I,I,I,I),policy=(I,P,I,I),history=(I,P,I),shipping=(I,P,I),host_stage=(I,P,I),resident_first=(I,P,I),panels=(I,P,I),head=(I,P),scores=(I,P,P,I),overlap=(I,P,I),give_back=(I,P,I),close=(None,P),reset=(I,P),prefix=(I,P,I,I),batch=(I,P,P,I,I,P),step=(I,P,I,I,P),draft=(I,P,I,I,P),
               trace=(I,P,P,I,I,P),stats=(I,P,P,I))
    for key,(result,*params) in funcs.items():
        method=getattr(lib,'tide_'+key);method.argtypes=params;method.restype=result
    return lib

class DeviceMeter:
    """WDDM may report less physical memory than CUDA's virtual allocation limit."""
    class Info(c.Structure):
        _fields_=[('total',U),('free',U),('used',U)]
    def __init__(self):
        self.api=None;self.device=P();self.deadline=0.
        if os.name!='nt' or os.environ.get('TIDE_NATIVE_BACKEND','cuda')!='cuda':return
        try:
            lib=c.WinDLL(str(Path(os.environ['SystemRoot'])/'System32/nvml.dll'))
            n=c.c_uint()
            if lib.nvmlInit_v2():return
            self.api=lib
            if lib.nvmlDeviceGetCount_v2(c.byref(n)) or n.value!=1 or lib.nvmlDeviceGetHandleByIndex_v2(0,c.byref(self.device)):self.close()
        except (OSError,AttributeError,KeyError):self.close()
    def read(self):
        if not self.api:return 0
        x=self.Info()
        try:
            if self.api.nvmlDeviceGetMemoryInfo(self.device,c.byref(x)):return 0
            return int(x.free>>20)
        except (OSError,AttributeError):return 0
    def close(self):
        api,self.api=self.api,None
        if api:
            try:api.nvmlShutdown()
            except (OSError,AttributeError):pass

class DraftPlan:
    """A bounded confidence gate, not a change to the target's token selection."""
    def __init__(self,stats):
        self.start=stats;self.strictness=.50;self.streak=0;self.pause=0
        self.vetoes=self.skips=0
    def depth(self,n):
        if self.pause:
            self.pause-=1;self.skips+=1;return 0
        self.mass=1.
        return n
    def allow(self,probability):
        self.mass*=max(0.,min(1.,probability))
        if self.mass>=self.strictness:return True
        self.vetoes+=1;return False
    def completed(self,guesses,verified,stats):
        # A cold layer pays for source reads even on a rejected suffix.
        requests=max(1,stats['requests']-self.start['requests']-
                     (stats['shared_in_tile']-self.start['shared_in_tile']))
        reads=stats['mapped_fetches']-self.start['mapped_fetches']
        target=.36+.32*min(1.,reads*3/requests)
        if guesses and guesses[0]!=verified[0]:
            target=max(target,.65);self.streak+=1
        elif guesses:
            self.streak=0
        elif self.mass<.22:self.streak+=1
        if self.streak>=2:
            self.pause=2;self.streak=0
        self.strictness=self.strictness*.45+target*.55;self.start=stats

class Native:
    learn_prefix=False
    prefill_width=4
    physical_splits=0
    deferred_heads=restored_heads=planned_anchor=0
    lookup=0;lookup_rows=lookup_kept=lookup_batches=lookup_rejected=0
    def lookup_depth(self,n):
        if type(n) is not int or not 0<=n<=3:raise ValueError('lookup depth must be 0..3')
        self.lookup=n
    def __init__(self,weights=ROOT.parent/'iq4',context=2048,cache=-1,mtp=False,host_cache=-1,lanes=2,hints=False,kv_local=32768,kv_host=0):
        self.lib=native_lib();self.ptr=None;self.context=context;self.mtp=mtp
        self.name=self.lib.tide_version().decode()
        self.paths=sources(weights,mtp)
        if not 0<context<=262144 or not -1<=cache<=16384 or not -1<=host_cache<=2048 or lanes not in (1,2):
            raise ValueError('invalid runtime resources')
        if not 0<=kv_local<=262144 or not 0<=kv_host<=6144:
            raise ValueError('invalid KV placement')
        if not self.name.startswith('Tide Core 0.2.11 /'):raise RuntimeError('wrong native library revision')
        self.meter=DeviceMeter()
        try:
            self.ptr=self.lib.tide_create(*(str(x).encode('utf8') if x else None for x in self.paths),context,cache,
                                          host_cache,lanes,int(bool(hints)),self.meter.read(),kv_local,kv_host)
            if not self.ptr:self.fail()
        except BaseException:
            self.meter.close();raise
        self.accepted=0;self.verified=0;self.prefixes={};self.reused=0;self.plan=None
        self.live=None;self.live_extra=0
    def fail(self):raise RuntimeError(self.lib.tide_error().decode('utf8',errors='replace'))
    def check(self,v):
        if v<0:self.fail()
        return v
    def close(self):
        if self.ptr:self.lib.tide_close(self.ptr);self.ptr=None
        self.prefixes.clear();self.live=None
        self.meter.close()
    def policy(self,mode,audit=False):
        if mode not in ('legacy','settled','recent','auto'):raise ValueError('unknown admission policy')
        return self.check(self.lib.tide_policy(self.ptr,('legacy','settled','recent','auto').index(mode),int(bool(audit))))
    def history_path(self,fast=True):
        return self.check(self.lib.tide_history(self.ptr,int(bool(fast))))
    def panels(self,enabled):
        if type(enabled) is not bool:raise ValueError('panels expects a boolean')
        return self.check(self.lib.tide_panels(self.ptr,int(enabled)))
    def resident_first(self,enabled=True):
        if type(enabled) is not bool:raise ValueError('resident_first expects a boolean')
        return bool(self.check(self.lib.tide_resident_first(self.ptr,int(enabled))))
    def host_stage(self,mode):
        choices=('off','spread','sweep')
        if mode not in choices:raise ValueError('invalid host staging policy')
        return self.check(self.lib.tide_host_stage(self.ptr,choices.index(mode)))
    def shipping(self,width):
        if type(width) is not int or width not in (0,2,4,8):raise ValueError('shipping width must be 0, 2, 4 or 8')
        return self.check(self.lib.tide_shipping(self.ptr,width))
    def overlap(self,enabled):
        return self.check(self.lib.tide_overlap(self.ptr,int(bool(enabled))))
    def give_back(self,mb):
        if not 0<mb<=32768:raise ValueError('invalid trim size')
        return self.check(self.lib.tide_give_back(self.ptr,mb))
    def pressure(self):
        now=time.monotonic()
        if now<self.meter.deadline:return
        self.meter.deadline=now+1.
        mb=self.meter.read()
        if 0<mb<1900:
            returned=self.give_back(2700-mb)
            if mb+returned<1100:raise MemoryError('insufficient physical GPU memory')
    def __enter__(self):return self
    def __exit__(self,*args):self.close()
    def reset(self):
        self.check(self.lib.tide_reset(self.ptr));self.accepted=self.verified=self.reused=0;self.prefixes.clear();self.plan=None
        self.live=None;self.live_extra=0;self.planned_anchor=0
        self.lookup_rows=self.lookup_kept=self.lookup_batches=self.lookup_rejected=0
    def stats(self):
        values=(U*len(KEYS))()
        self.check(self.lib.tide_stats(self.ptr,values,len(KEYS)))
        report=dict(zip(KEYS,values))
        report['wide_fallbacks']+=self.physical_splits
        return dict(report,accepted=self.accepted,verified=self.verified,reused=self.reused,
                    planned_anchor=self.planned_anchor,deferred_heads=self.deferred_heads,restored_heads=self.restored_heads,
                    lookup_rows=self.lookup_rows,lookup_kept=self.lookup_kept,lookup_batches=self.lookup_batches,
                    lookup_rejected=self.lookup_rejected,live_extra=self.live_extra,live_span=len(self.live[0]) if self.live else 0,
                    confidence_vetoes=self.plan.vetoes if self.plan else 0,skipped_drafts=self.plan.skips if self.plan else 0)
    def scores(self):
        values=(c.c_float*TOKEN_COUNT)()
        top=self.check(self.lib.tide_scores(self.ptr,values,TOKEN_COUNT))
        return top,values
    def consume(self,token,output=True,logits=None):
        self.live=None
        return self.check(self.lib.tide_step(self.ptr,token,int(output),logits))
    def predict(self,token,depth=0,logits=None):
        self.live=None
        return self.check(self.lib.tide_draft(self.ptr,token,depth,logits))
    def batch(self,tokens,mode):
        n=len(tokens)
        if not 1<=n<=(4 if mode==2 else 8) or mode not in (0,1,2) or any(not 0<=t<TOKEN_COUNT for t in tokens):
            raise ValueError('invalid tile')
        if n>4:
            physical=self.meter.read()
            if 0<physical<2100:
                self.physical_splits+=1
                self.batch(tokens[:4],0)
                _,tail=self.batch(tokens[4:],mode)
                return n,[-1]*4+tail
        ids=(I*n)(*tokens);out=(I*n)(*([-1]*n))
        self.live=None
        count=self.check(self.lib.tide_batch(self.ptr,ids,n,mode,out))
        return count,list(out)[:count]
    def trace(self,ids,layers=4):
        if not 1<=len(ids)<=8 or not 1<=layers<=40: raise ValueError('trace dimensions')
        src=(I*len(ids))(*ids)
        rows=(c.c_byte*(98368*layers*len(ids)))()
        self.prefixes.clear();self.live=None;self.live_extra=0
        self.check(self.lib.tide_trace(self.ptr,src,len(ids),layers,rows))
        return rows
    def stream(self,prompt,limit=64,depth=0,stops=(248044,248046),cancel=lambda:False,reuse=False,anchor=0,tiled=True,adaptive=False):
        if self.prefill_width not in (1,4,8):raise ValueError('invalid prefill width')
        if not prompt or not 0<limit<=self.context or len(prompt)+limit-1>self.context:raise ValueError('context limit')
        if not 0<=depth<=4 or depth and not self.mtp:raise ValueError('invalid MTP depth')
        prompt=tuple(prompt)
        if not reuse:anchor=0
        elif self.learn_prefix:anchor=place(prompt,anchor,self.prefixes.get(1))
        valid=[(len(prefix),slot,predicted) for slot,(prefix,predicted) in self.prefixes.items()
               if reuse and prompt[:len(prefix)]==prefix]
        # Promote the current state without copying another full RNN snapshot.
        # Only the precise token sequence counts; text-equivalent strings can
        # have different BPE boundaries after a message is reformatted.
        active,self.live=self.live,None
        self.live_extra=0
        if reuse and active and prompt[:len(active[0])]==active[0]:
            used=len(active[0]);token=active[1]
            if used!=self.stats()['position']:raise RuntimeError('lost transcript frontier')
            self.accepted=self.verified=0;self.reused=used
            self.live_extra=used-max((x[0] for x in valid),default=0)
        elif valid:
            used,slot,token=max(valid)
            self.accepted=self.verified=0
            self.reused=self.check(self.lib.tide_prefix(self.ptr,slot,1))
            self.prefixes={k:r for k,r in self.prefixes.items() if len(r[0])<=used}
            if used!=self.reused:raise RuntimeError('prefix synchronisation')
        else:
            self.reset();used=0
        self.planned_anchor=anchor
        if used==len(prompt) and token is None:
            # A formerly internal checkpoint is now the exact end of input.
            # Compute only the final head from the restored hidden state.
            if cancel():return
            self.pressure()
            token=self.check(self.lib.tide_head(self.ptr))
            self.restored_heads+=1
        i=used
        while i<len(prompt):
            if cancel():
                if tiled and self.prefill_width>4 and i>used:
                    self.check(self.lib.tide_give_back(self.ptr,0))
                return
            self.pressure()
            end=min(len(prompt),i+(self.prefill_width if tiled else 1))
            if reuse and i<anchor<end:end=anchor
            keep=reuse and end==anchor and end<len(prompt)
            final=end==len(prompt)
            _,top=self.batch(prompt[i:end],int(final))
            if final:token=top[-1]
            if reuse and (final or keep):
                slot=int(final)
                self.check(self.lib.tide_prefix(self.ptr,slot,0))
                self.prefixes[slot]=(prompt[:end],token if final else None)
                if keep:self.deferred_heads+=1
            i=end
        self.plan=DraftPlan(self.stats()) if adaptive and depth else None
        produced=0;committed=[]
        self.lookup_rows=self.lookup_kept=self.lookup_batches=self.lookup_rejected=0
        echo=Echo(prompt) if self.lookup and tiled else None
        def promote():
            # EOS has already consumed all visible text. At a length stop, the
            # last emitted token has not been consumed. Record inputs, not outputs.
            # Interruptions, abandoned generators and unseen stop suffixes never
            # reach this point.
            if reuse:
                complete=prompt+tuple(committed)
                if self.stats()['position']!=len(complete):raise RuntimeError('transcript misalignment')
                self.live=complete,token
        while produced<limit:
            if cancel():return
            if token in stops:promote();return
            yield token
            produced+=1
            if cancel():return
            if produced==limit:promote();return
            self.pressure()
            if echo:echo.push(token)
            span=echo.suggest(min(self.lookup,limit-produced-1),stops) if echo else []
            current=0 if span else (self.plan.depth(depth) if self.plan else depth)
            # The verifier itself always predicts the last output. Do not
            # spend a draft pass on a bonus token or beyond the output budget.
            useful=min(current,3 if tiled else 4,limit-produced-1)
            if not useful and not span:
                if reuse:committed.append(token)
                token=self.consume(token);continue
            seed=token;drafts=span if span else []
            for j in range(useful):
                if cancel():return
                seed=self.predict(seed,j)
                if self.plan and not self.plan.allow(self.lib.tide_mass(self.ptr)):break
                drafts.append(seed)
                if seed in stops:break
            inputs=[token]
            if tiled:
                for candidate in drafts[:min(3,limit-produced-1)]:
                    if candidate in stops:break
                    inputs.append(candidate)
                count,verified=self.batch(inputs,2)
            else:
                verified=[self.consume(token)]
                for guess in drafts:
                    if guess in stops or guess!=verified[-1] or len(verified)>=limit-produced:break
                    verified.append(self.consume(guess))
                count=len(verified)
            if reuse:
                committed.append(token);committed.extend(verified[:count-1])
            if span:
                credited=echo.settle(span,verified)
                self.lookup_rows+=len(span);self.lookup_kept+=credited;self.lookup_batches+=1
                self.lookup_rejected+=int(credited<len(span))
                # Do not charge the independent MTP estimator for this tile.
                if self.plan:self.plan.start=self.stats()
            else:
                for proposal,real in zip(drafts,verified):
                    self.verified+=1
                    if proposal!=real:break
                    self.accepted+=1
                if self.plan:self.plan.completed(drafts,verified,self.stats())
            for pending in verified[:count-1]:
                if cancel() or pending in stops:return
                if echo:echo.push(pending)
                yield pending
                produced+=1
            token=verified[count-1]