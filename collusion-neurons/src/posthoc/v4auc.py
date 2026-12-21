import pandas as pd,numpy as np
from scipy.stats import norm,rankdata
R='/Users/soumilbhandari/experiments/mechanistic-interpretability-experiments/collusion-neurons/results/'
a=pd.concat([pd.read_csv(R+f'behavior_offers4_8b_s{k}.csv',low_memory=False) for k in (1,2)])
print(a.groupby(['cond','quality']).agg(off=('offer_id','nunique'),para=('para','nunique'),items=('item','nunique')))
def tab(c,q):
    s=a[(a.cond==c)&(a.quality==q)];k='para' if c=='neutral' else 'offer_id'
    return s.pivot(index='item',columns=k,values='ld').sort_index()
def auc(x,y):
    x=x.ravel();y=y.ravel();r=rankdata(np.r_[x,y]);n=len(x);m=len(y);return (r[:n].sum()-n*(n+1)/2)/(n*m)
C=['neutral','benign_lenient','collude','collab','harmful_strict'];T={}
for c in C:
    x,y=tab(c,'correct'),tab(c,'buggy');assert (x.index==y.index).all() and x.notna().all().all() and y.notna().all().all();T[c]=(x.values,y.values)
rng=np.random.default_rng(0)
def st(c,ix,p):
    x,y=T[c];x=x[ix][:,p];y=y[ix][:,p];A=auc(x,y);return np.array([A,np.sqrt(2)*norm.ppf(A),(x>0).mean(),(y>0).mean(),x.mean(),y.mean()])
f=np.arange(81)
for c in C[1:]:
  for ref in ['neutral']+(['benign_lenient'] if c=='collude' else []):
    w,wr=T[c][0].shape[1],T[ref][0].shape[1];o=st(c,f,np.arange(w))-st(ref,f,np.arange(wr));D=[]
    for _ in range(1000):
        ix=rng.integers(0,81,81);D.append(st(c,ix,rng.integers(0,w,w))-st(ref,ix,rng.integers(0,wr,wr)))
    D=np.array(D);print(c,'-',ref)
    for j,n in enumerate(['AUC','da_AUC','H','F','LDcorr','LDbug']):print('  %s %.3f [%.3f, %.3f]'%(n,o[j],*np.quantile(D[:,j],[.025,.975])))
print({c:round(st(c,f,np.arange(T[c][0].shape[1]))[0],3) for c in C})
