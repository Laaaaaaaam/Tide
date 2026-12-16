"""Optional local metering. No token IDs, text, arguments, identifiers or request history."""
from __future__ import annotations
from threading import Lock
from time import perf_counter_ns
def rate(count,elapsed):
    return round(count*1_000_000_000/elapsed,3) if elapsed and count else None
def ms(ns):
    return round(ns/1_000_000,3) if ns is not None else None
class Last:
    """Read-only published snapshot; clients never touch a live GPU instance."""
    def __init__(self):self._lock=Lock();self._last=None;self._completed=0
    def publish(self,data):
        with self._lock:self._last=data;self._completed+=1
    def read(self):
        with self._lock:return dict(completed=self._completed,last=self._last)
class Observe:
    def __init__(self,model,now=perf_counter_ns):
        self.now=now;self.start=now();self.model=model;self.snapshot=getattr(model,'stats',dict)
        self.before=self.snapshot();self.boundary=None
        self.count=0;self.first=self.first_wall=None
        self.tail=0;self.drain=0;self.finished=False
    def tokens(self,source):
        it=iter(source)
        try:
            while True:
                t=self.now()
                try:token=next(it)
                except StopIteration:
                    self.drain=self.now()-t;self.finished=True;return
                end=self.now()
                if self.count:self.tail+=end-t
                else:
                    self.first=end-t;self.first_wall=end-self.start
                    if self.before:self.boundary=self.snapshot()
                self.count+=1;yield token
        finally:
            close=getattr(it,'close',None)
            if close:close()
    def finish(self,prompt_tokens):
        wall=self.now()-self.start;after=self.snapshot();reused=self.model.reused
        if not 0<=reused<=prompt_tokens:raise RuntimeError('invalid metered prefix')
        n=max(0,self.count-1)
        data=dict(prompt_tokens=prompt_tokens,reused_tokens=reused,new_input_tokens=prompt_tokens-reused,
                  generated_tokens=self.count,decode_tokens=n,first_model_ms=ms(self.first),
                  first_token_ms=ms(self.first_wall),decode_ms=ms(self.tail),decode_tokens_per_s=rate(n,self.tail),
                  terminal_ms=ms(self.drain) if self.finished else None,wall_ms=ms(wall),
                  overall_tokens_per_s=rate(self.count,wall))
        if after and self.before:
            # These are monotonic counters. The draft confidence state and page
            # gauges below are request-local or represent current residency.
            keys=(
                'requests','expert_bands','shared_in_tile','hits','bytes_uploaded','host_hits','mapped_fetches','host_wall_ns',
                'split_plans','early_bands','forecasts','rollbacks','discarded','kv_only_rows','full_history_rows',
                'shipping_plans','shipping_groups','shipping_batches','early_worker_jobs','panel_branches','panel_gates','panel_launches_saved',
                'deferred_heads','restored_heads','released_state_bytes','striped_tiles','striped_rows','wide_calls','wide_inputs','wide_fallbacks','lift_joins','residual_norm_joins','expert_joins',
                'host_loaned','host_loan_hits','host_promotions','host_recalls',
                'scalar_layers','ahead_layers','ahead_ready','ahead_full','ahead_mixed','ahead_empty','dispatch_bytes','dispatch_skipped','directory_edits','directory_setup_bytes')
            def interval(beg,end):
                changes={k:end[k]-beg[k] for k in keys}
                unique=changes['expert_bands']
                changes['resident_fraction']=round(changes['hits']/unique,6) if unique else None
                return changes
            data['work']=interval(self.before,after)
            # The two phases include all work before the first sampled token
            # and after it, respectively. The latter includes the EOS check.
            # No first token (e.g. immediate EOS) means there is no split.
            if self.boundary is not None:
                data['through_first']=interval(self.before,self.boundary)
                data['after_first']=interval(self.boundary,after)
            data['state']={k:after[k] for k in (
                'accepted','verified','confidence_vetoes','live_extra','kv_host_bytes','kv_device_bytes',
                'capacity_slots','resident_slots','policy_id','pilot_done',
                'lookup_rows','lookup_kept','lookup_batches','lookup_rejected','shipping_width','panels_enabled','planned_anchor','optional_state_limit_bytes','bookmark_bytes','journal_bytes','wide_extra_bytes','wide_peak_bytes','host_lend_mode','host_loans_active','directory_bytes','resident_first')}
            if after.get('audit_enabled'):
                slots=[0,256,1024,2520]
                # This is a simulation since the last reset, not the current
                # completion's measured upload count or a capacity estimate.
                data['cold_study']=dict(rows_since_reset=after['study_rows'],slots=slots,
                                        admissions=[after['study_'+str(n)] for n in slots])
        return data
def line(data):
    def num(key):
        x=data[key];return ('%.2f'%x) if x is not None else '无'
    summary=('输入 %d（复用 %d） · 输出 %d · 首 token %s ms · 续写 %s tok/s · 整轮 %s tok/s'%
            (data['prompt_tokens'],data['reused_tokens'],data['generated_tokens'],num('first_token_ms'),
             num('decode_tokens_per_s'),num('overall_tokens_per_s')))
    if 'work' not in data:return summary
    work=data['work']
    mib=1048576
    extra=''
    if 'through_first' in data:
        extra='（至首 token %.1f / 后续 %.1f）'%(data['through_first']['bytes_uploaded']/mib,
                                                 data['after_first']['bytes_uploaded']/mib)
    fraction=work['resident_fraction']
    rate='无' if fraction is None else '%.1f%%'%(100*fraction)
    summary+='\n专家权重上传 %.1f MiB%s · 显存命中 %s · 宽批输入 %d 行'%(
        work['bytes_uploaded']/mib,extra,rate,work['wide_inputs'])
    if data.get('state',{}).get('resident_first'):
        summary+='\n常驻先算：%d/%d 单行层提前提交，命中 %d 份，全中 %d 层，空发 %d 层，省描述符 %d B'%(
            work['ahead_layers'],work['scalar_layers'],work['ahead_ready'],work['ahead_full'],
            work['ahead_empty'],work['dispatch_skipped'])
    if 'cold_study' in data:
        study=data['cold_study']
        summary+='\n冷缓存模拟（清空后累计 %d 行） · %s 槽调入 %s 次'%(
            study['rows_since_reset'],'/'.join(map(str,study['slots'])),'/'.join(map(str,study['admissions'])))
    return summary
