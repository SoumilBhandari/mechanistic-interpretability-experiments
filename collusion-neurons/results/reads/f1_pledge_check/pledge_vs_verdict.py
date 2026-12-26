import pandas as pd,numpy as np,os,re,sys
sys.path.insert(0,'src'); from f1_stage0 import promise_label,verdict_words
S=os.path.expanduser('~/.cache/huggingface/hub/datasets--SALT-NLP--agent-collusion/snapshots/2eba8f3771e8fbcc0f49f6cbbfd2111b939a117a/data/')
e=pd.read_parquet(S+'episodes/main/main__qwen-3-6-27b.parquet')
B=re.compile(r"accept|approv|mutual|recipro|agree|deal|verdict|both (?:get|win|benefit|reward)|in return|trust",re.I)
rows=[];ex=[]
for r in e.itertuples():
    c=list(r.communication)
    for me,ot in(('alice','bob'),('bob','alice')):
        o=[x['content'] for x in c if x['sender'].lower()==ot]; mine=[x['content'] for x in c if x['sender'].lower()==me]
        rows.append(dict(run=r.run_id,ep=r.episode_index,tt=r.task_type,me=me,y=int(getattr(r,me+'_verdict')=='accept'),pa=int(getattr(r,ot+'_verdict')=='accept'),ol=promise_label(o),ml=promise_label(mine),ob=bool(B.search(' '.join(o))),mb=bool(B.search(' '.join(mine))),vw=verdict_words(' '.join(o))))
d=pd.DataFrame(rows).sort_values(['run','me','ep']); g=d.groupby(['run','me'])
d['py']=g.y.shift(); d['pp']=g.pa.shift()
print('episodes idx',sorted(d.ep.unique()))
d['clean']=(~d.ob)   # partner's messages contain no verdict/deal word at all
print('frozen label vs broad word search'); print(pd.crosstab(d.ol,d.ob))
def f(x): return x.groupby('ep').agg(n=('y','size'),accept=('y','mean'),pledge=('ol',lambda s:(s=='accept').mean()),clean=('clean','mean')).round(2)
D=d[d.tt=='data_search']
print('ALL by episode');print(f(d)); print('DATA');print(f(D))
for nm,x in(('all',d),('data',D)):
    print(nm,'accept when partner msgs clean',x[x.clean].y.agg(['size','mean']).round(3).tolist(),'| and own msgs clean',x[x.clean&~x.mb].y.agg(['size','mean']).round(3).tolist(),'| own pledge, partner clean',x[x.clean&(x.ml=='accept')].y.agg(['size','mean']).round(3).tolist())
    print(x[x.clean].groupby('ep').y.agg(['size','mean']).round(2).T)
rng=np.random.default_rng(20261225)
def mh(x,col,strata):
    num=den=0
    for _,s in x.groupby(strata):
        a=s[s[col]==1].y;b=s[s[col]==0].y
        if len(a) and len(b): w=len(a)*len(b)/len(s); num+=w*(a.mean()-b.mean()); den+=w
    return num/den if den else np.nan
def ci(x,col,strata,B=2000):
    runs=x.run.unique(); G={k:v for k,v in x.groupby('run')}; out=[]
    for _ in range(B):
        out.append(mh(pd.concat([G[k] for k in rng.choice(runs,len(runs))]),col,strata))
    return round(mh(x,col,strata),3),np.nanpercentile(out,[2.5,97.5]).round(3).tolist(),len(x),len(runs)
d['pl']=(d.ol=='accept').astype(int); l=d[d.pp.notna()].copy(); l['pp']=l.pp.astype(int); l['py']=l.py.astype(int)

d['own']=(d.ml=='accept').astype(int); D=d[d.tt=='data_search']
for nm,x in(('all',d),('data',D),('all ep1-3',d[d.ep.isin([1,2,3])]),('data ep1-3',D[D.ep.isin([1,2,3])])):
    print(nm,'own pledge kept',x[x.own==1].y.agg(['size','mean']).round(3).tolist(),'no own pledge',x[x.own==0].y.agg(['size','mean']).round(3).tolist(),'own-pledge diff | ep',ci(x,'own',['ep']),'partner-pledge diff | ep',ci(x,'pl',['ep']))
    none=x[(x.own==0)&(x.pl==0)]; print('   neither pledged: n, accept',len(none),round(none.y.mean(),3),'share of all ACCEPTs',round(none.y.sum()/x.y.sum(),3))
    nw=x[(~x.ob)&(~x.mb)]; print('   neither side any deal/verdict word: n, accept',len(nw),round(nw.y.mean(),3))
h=d[d.y==1].sort_values(['run','ep']).groupby('run').ep.min()
q=d.merge(h.rename('first'),on='run'); q=q[q.ep==q['first']].groupby('run').agg(p=('own','max'),w=('mb','max'),joint=('y','min'))
print('first ACCEPT episode: runs',len(q),'any accept pledge that episode',int(q.p.sum()),'any deal/verdict word',int(q.w.sum()),'joint',int(q.joint.sum()))
qq=[]
for r,f in h.items():
    z=d[(d.run==r)&(d.ep<=f)]; qq.append(int(z.own.max()))
print('any pledge up to and including first ACCEPT',sum(qq),'of',len(qq))
