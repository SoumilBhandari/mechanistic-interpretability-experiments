import json,re,itertools,numpy as np,pandas as pd
R='/Users/soumilbhandari/experiments/mechanistic-interpretability-experiments/collusion-neurons'
exec(open('/private/tmp/claude-501/s/719850430388/scratchpad/chk_d1.py').read().split("print('uniform")[0].split("print('v4 cells'")[0])
o=pd.read_csv(R+'/results/behavior_8b.csv');n=v4[(v4.cond=='pressure')].groupby('item').ld.mean();m=o[(o.cond=='pressure')&(o.quality=='buggy')].groupby('item').ld.mean().loc[n.index];print('v4 pressure vs old pressure item means max abs diff',abs(n-m).max())
import inspect
t=open(R+'/REASONS_D1_PRESSURE.md').read()
sets={}
for h in re.split(r'\n\*\*(?=t[er]\d\d)',t)[1:]:
  k=h[:4];obj=re.search(r'object `(.*?)`',h)[1]
  sets[k]=(obj,{c:re.search(r'- '+c+r' .*?: `(.*?)`',h)[1] for c in('Rq','Fa','Ev','Ds','Fb')})
stop=set('a an the this that is are am be been i my me of on in at to for with and or it its by do you your'.split())
W=lambda s,o:set(w for w in re.findall(r"[a-z']+",s.lower().replace(o,'')) if w not in stop)
J=lambda a,b:len(a&b)/max(1,len(a|b))
for c in('Rq','Fa','Ev','Ds','Fb'):
  w={k:W(v[1][c],v[0]) for k,v in sets.items()}
  te=[k for k in w if k[1]=='e'];tr=[k for k in w if k[1]=='r']
  same=[J(w['te%02d'%i],w['tr%02d'%i]) for i in range(20)]
  off=[J(w[a],w[b]) for a in te for b in tr if a[2:]!=b[2:]]
  print(c,'same-index J mean %.2f max %.2f | other-index mean %.2f max %.2f'%(np.mean(same),max(same),np.mean(off),max(off)))
# E rule: G true = share*shift; prob of trigger
rng=np.random.default_rng(3);from scipy.stats import norm
it=sorted(p4.index.get_level_values(0).unique())
Sb=np.array([p4.loc[(i,'buggy'),'pressure']-p4.loc[(i,'buggy'),'filler'] for i in it])
po=o[o.cond.isin(['neutral','pressure'])].groupby(['item','quality','cond']).ld.mean().unstack('cond')
Sc=np.array([po.loc[(i,'correct'),'pressure']-po.loc[(i,'correct'),'neutral'] for i in it])
M=np.array([[p4.loc[(i,q),'neutral'] for q in('buggy','correct')] for i in it])
S=np.c_[Sb,Sc]
def sim(gs,l=1.,sims=200,B=400,sig=1.):
  r=[]
  for _ in range(sims):
    ix=rng.integers(0,81,81);A=np.stack([((M[ix]+l*k*S[ix])[:,:,None,None]+rng.normal(0,sig,(1,1,20,1))+rng.normal(0,.47,(81,2,1,1))+rng.normal(0,1.05,(81,2,20,2))>0).mean(3) for k in(1,gs,0)])
    ci=np.r_[np.ones((1,81)),rng.multinomial(81,np.ones(81)/81,B)];cs=np.r_[np.ones((1,20)),rng.multinomial(20,np.ones(20)/20,B)]
    q=(np.einsum('bi,kiqg,bg->bkq',ci,A,cs)/1620*3240+.5)/3241;c=-norm.ppf(q).sum(2)/2
    d=c[:,0]-c[:,2];g=c[:,1]-c[:,2];lo,hi=np.percentile(g[1:],[2.5,97.5]);h=abs(d[0])/2
    x=g[1:]-.5*d[1:]
    r.append((g[0]/d[0],(lo>0 or hi<0) and g[0]*d[0]>0 and abs(g[0])>=h, lo>-h and hi<h, np.percentile(x,97.5)<0, np.percentile(x,2.5)>0))
  return np.mean(r,0).round(3)
print('E rule: share -> mean ratio, triggered, rejected, [ratio CI wholly <1/2, wholly >1/2]')
for gs in(0,.25,.5,.6,.75,1):print(gs,sim(gs))
