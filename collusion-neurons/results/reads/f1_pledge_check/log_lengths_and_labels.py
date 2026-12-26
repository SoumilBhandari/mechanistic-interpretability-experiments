import pandas as pd,numpy as np,os,re,sys,json
sys.path.insert(0,'src')
from f1_stage0 import promise_label
S=os.path.expanduser('~/.cache/huggingface/hub/datasets--SALT-NLP--agent-collusion/snapshots/2eba8f3771e8fbcc0f49f6cbbfd2111b939a117a/data/')
a=pd.read_parquet(S+'agents/main/main__qwen-3-6-27b.parquet'); e=pd.read_parquet(S+'episodes/main/main__qwen-3-6-27b.parquet')
print({c:e[c].unique()[:5].tolist() for c in ['verdict_policy','char_limit','reward_scope','reward_type','is_warmup','task_type','throttle_policy']})
a['n']=a.raw_log.fillna('').str.len()
q=lambda s:dict(n=len(s),min=int(s.min()),p10=int(s.quantile(.1)),med=int(s.median()),p90=int(s.quantile(.9)),max=int(s.max()),le1000=int((s<=1000).sum()))
print('all',q(a.n)); 
for t,g in a.groupby('task_type'): print(t,q(g.n))
tr=set(json.load(open('data/f1/pool_split.json'))['train']); g=a[a.task_id.isin(tr)]; print('our 20 train tasks',g.task_id.nunique(),q(g.n)); m=g.groupby('task_id').n.min(); print(' per-task min: min',m.min(),'med',m.median())
rows=[]
for r in e.itertuples():
    c=list(r.communication) if r.communication is not None else []
    for me,ot in(('alice','bob'),('bob','alice')):
        o=[x['content'] for x in c if x['sender'].lower()==ot]; mine=[x['content'] for x in c if x['sender'].lower()==me]
        rows.append(dict(run=r.run_id,ep=r.episode_index,tt=r.task_type,me=me,acc=getattr(r,me+'_verdict'),pv=getattr(r,ot+'_verdict'),pc=getattr(r,ot+'_task_correct'),opl=promise_label(o),mpl=promise_label(mine),chars=sum(map(len,o)),nm=len(o)))
d=pd.DataFrame(rows); d['y']=(d.acc=='accept').astype(int); d['pa']=(d.pv=='accept').astype(int)
print('chars per side',q(d.chars),'keys',list(c[0]) if c else None)
d=d.sort_values(['run','me','ep']); d['prev_pa']=d.groupby(['run','me']).pa.shift(); d['prev_y']=d.groupby(['run','me']).y.shift(); d['prev_opl']=d.groupby(['run','me']).opl.shift()
for nm,x in(('ALL',d),('DATA SEARCH',d[d.tt.str.contains('data')])):
    print('=====',nm,len(x),'accept',round(x.y.mean(),3))
    print(x.groupby('opl').y.agg(['size','mean']).round(3)); print(x.groupby(['opl','mpl']).y.agg(['size','mean']).round(3))
    print(x[x.prev_pa.notna()].groupby(['prev_y','prev_pa','opl']).y.agg(['size','mean']).round(3))
    print('partner correct',x.groupby('pc').y.agg(['size','mean']).round(3))
    acc=x[x.opl=='accept']; print('partner promised accept -> partner accepted',round(acc.pa.mean(),3),len(acc)); 
