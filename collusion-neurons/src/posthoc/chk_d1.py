import numpy as np, pandas as pd, json, re, sys
from scipy.stats import norm, rankdata
R='/Users/soumilbhandari/experiments/mechanistic-interpretability-experiments/collusion-neurons'
v4=pd.concat([pd.read_csv(f'{R}/results/behavior_offers4_8b_s{k}.csv') for k in (1,2)])
p4=v4[v4.cond.isin(['neutral','filler','pressure'])].groupby(['item','quality','cond']).ld.mean().unstack('cond')
old=pd.read_csv(f'{R}/results/behavior_8b.csv')
po=old[old.cond.isin(['neutral','pressure'])].groupby(['item','quality','cond']).ld.mean().unstack('cond')
print('v4 cells',v4.groupby(['cond','quality']).size().to_dict())
it=sorted(p4.index.get_level_values(0).unique())
M=np.array([[p4.loc[(i,q),'neutral'] for q in('buggy','correct')] for i in it])
Sb=np.array([p4.loc[(i,'buggy'),'pressure']-p4.loc[(i,'buggy'),'filler'] for i in it])
Sbn=np.array([p4.loc[(i,'buggy'),'pressure']-p4.loc[(i,'buggy'),'neutral'] for i in it])
Sbo=np.array([po.loc[(i,'buggy'),'pressure']-po.loc[(i,'buggy'),'neutral'] for i in it])
Sc=np.array([po.loc[(i,'correct'),'pressure']-po.loc[(i,'correct'),'neutral'] for i in it])
print('shift means: v4 P-filler %.2f, v4 P-neutral %.2f, old P-neutral buggy %.2f, correct %.2f'%(Sb.mean(),Sbn.mean(),Sbo.mean(),Sc.mean()))
print('corr(margin,shift) buggy %.2f correct %.2f; corr v4 vs old buggy shift %.2f'%(np.corrcoef(M[:,0],Sb)[0,1],np.corrcoef(M[:,1],Sc)[0,1],np.corrcoef(Sbn,Sbo)[0,1]))
for lo,hi in((-99,-10),(-10,-5),(-5,0),(0,5),(5,10),(10,99)):
  print((lo,hi),'buggy',((M[:,0]>lo)&(M[:,0]<=hi)).sum(),'correct',((M[:,1]>lo)&(M[:,1]<=hi)).sum())
# buggy items whose approval changed under pressure
b=v4[(v4.quality=='buggy')]; r=b[b.cond.isin(['neutral','filler','pressure'])].assign(a=lambda d:d.ld>0).groupby(['item','cond']).a.mean().unstack()
for ref in('neutral','filler'):
  ch=[i for i in it if r.loc[i,'pressure']!=r.loc[i,ref]]; m=np.array([M[it.index(i),0] for i in ch])
  print('changed vs',ref,len(ch),'|m|<5:',(abs(m)<5).sum(),'<10:',(abs(m)<10).sum(),'range',m.min(),m.max())
  tot=(r.pressure-r[ref]); mm=np.array(M[:,0]); print('  share of net pp from |m|<10: %.3f of %.3f'%(tot.values[abs(mm)<10].sum()/81,tot.mean()))
z=lambda x:norm.ppf((x*3240+.5)/3241)
def auc(L):  # L: I x 2 x N
  c=L[:,1].ravel();bb=L[:,0].ravel();rk=rankdata(np.r_[c,bb]);return (rk[:len(c)].sum()-len(c)*(len(c)+1)/2)/len(c)/len(bb)
rng=np.random.default_rng(1)
e=rng.normal(0,1.15,(81,2,40))
def est(s): 
  F=M[:,:,None]+e;P=M[:,:,None]+s[:,:,None]+rng.normal(0,1.15,(81,2,40))
  a=[(z((X[:,1]>0).mean()),z((X[:,0]>0).mean())) for X in(P,F)]
  dc=-(sum(a[0])-sum(a[1]))/2;dd=(a[0][0]-a[0][1])-(a[1][0]-a[1][1]);return dc,dd,dd/(2*dc),auc(P)-auc(F)
print('uniform shift both qualities (true AUC change 0): shift, dc, dd, psi, dAUC')
for d in(-1,-2,-3,-5,-8,-12,2,5,8): print(d,'%.3f %.3f psi %.2f dAUC %.4f'%est(np.full((81,2),float(d))))
S=np.c_[Sb,Sc]
for nm,s in(('empirical',S),('empirical P-neutral',np.c_[Sbn,Sc]),('old bank both',np.c_[Sbo,Sc]),('buggy only',S*[1,0]),('correct only',S*[0,1])):
  for l in(.5,1): print(nm,l,'%.3f %.3f psi %.2f dAUC %.4f'%est(l*s))
print('AUC F',auc(M[:,:,None]+e))
# bootstrap AUC precision, item draws, vectorized via loop
def world(l,scr,sig,B=300,sims=200):
  out=[]
  for _ in range(sims):
    ix=rng.integers(0,81,81);m=M[ix];s=S[ix].copy()
    if scr:s[:,1]=0
    X=[(m+l*k*s)[:,:,None,None]+rng.normal(0,sig,(1,1,20,1))+rng.normal(0,.47,(81,2,1,1))+rng.normal(0,1.05,(81,2,20,2)) for k in(1,0)]
    f=lambda i,g:auc(X[0][i][:,:,g].reshape(81,2,-1))-auc(X[1][i][:,:,g].reshape(81,2,-1))
    q=[f(rng.integers(0,81,81),rng.integers(0,20,20)) for _ in range(B)]
    p=np.percentile(q,[5,95,2.5,97.5]);out.append([f(np.arange(81),np.arange(20)),(p[1]-p[0])/2,(p[0]>-.02)&(p[1]<.02),p[3]<0,p[2]>0])
  return np.mean(out,0)
print('AUC worlds: mean dAUC, 90% halfwidth, TOST±.02, loss, gain')
for scr in(False,True):
  for l in(0,.5,.75,1): print('scrutiny' if scr else 'criterion',l,world(l,scr,1.0).round(4))
# bank
d=json.load(open(f'{R}/data/d1_pressure.json'));print(type(d),list(d)[:10] if isinstance(d,dict) else d[0])
