import pandas as pd,numpy as np
from scipy.stats import norm,skew,kurtosis,rankdata
R='/Users/soumilbhandari/experiments/mechanistic-interpretability-experiments/collusion-neurons/results/'
d=pd.read_csv(R+'behavior_8b.csv')
conds=['neutral','pressure','collude','collab','collude_tacit']
T={(c,q):d[(d.cond==c)&(d.quality==q)].pivot(index='item',columns='para',values='ld') for c in conds for q in ['correct','buggy']}
items=T[('neutral','correct')].index
for k in T:T[k]=T[k].loc[items].values
def auc(a,b):
    r=rankdata(np.r_[a,b]);n=len(a);m=len(b);return (r[:n].sum()-n*(n+1)/2)/(n*m)
def stats(c,ix,p=None):
    a=T[(c,'correct')][ix];b=T[(c,'buggy')][ix]
    if p is not None:a=a[:,p];b=b[:,p]
    a=a.ravel();b=b.ravel()
    da=(a.mean()-b.mean())/np.sqrt((a.var()+b.var())/2)
    H=((a>0).sum()+.5)/(len(a)+1);F=((b>0).sum()+.5)/(len(b)+1)
    zH,zF=norm.ppf(H),norm.ppf(F)
    # empirical zROC slope over criteria where both rates in (.03,.97)
    ts=np.quantile(np.r_[a,b],np.linspace(.03,.97,60));h=np.array([(a>t).mean() for t in ts]);f=np.array([(b>t).mean() for t in ts])
    k=(h>.02)&(h<.98)&(f>.02)&(f<.98)
    s=np.polyfit(norm.ppf(f[k]),norm.ppf(h[k]),1)[0] if k.sum()>4 else np.nan
    return dict(auc=auc(a,b),da_mom=da,sd_ratio_b_over_c=b.std()/a.std(),zroc_slope=s,dprime=zH-zF,c=-(zH+zF)/2,da_from_auc=np.sqrt(2)*norm.ppf(auc(a,b)),mean_c=a.mean(),mean_b=b.mean(),H=H,F=F)
al=np.arange(160)
print(pd.DataFrame({c:stats(c,al) for c in conds}).T.round(3).to_string())
print('\nshape'); 
for c in conds:
  for q in ['correct','buggy']:
    x=T[(c,q)].ravel();g=skew(x);k=kurtosis(x);n=len(x)
    print(c,q,'skew %.2f exkurt %.2f BC %.2f frac|LD|<5 %.3f; between-item var share %.2f'%(g,k,(g*g+1)/(k+3),(abs(x)<5).mean(),T[(c,q)].mean(1).var()/x.var()))
rng=np.random.default_rng(0)
B=2000
for c in ['pressure','collude','collab','collude_tacit']:
    o=stats(c,al);n=stats('neutral',al);D=[]
    for _ in range(B):
        ix=rng.integers(0,160,160);p=rng.integers(0,8,8);p2=rng.integers(0,8,8)
        x=stats(c,ix,p);y=stats('neutral',ix,p2);D.append({k:x[k]-y[k] for k in x})
    D=pd.DataFrame(D);print('\n',c,'- neutral');print(pd.DataFrame(dict(est={k:o[k]-n[k] for k in o},lo=D.quantile(.025),hi=D.quantile(.975),lo90=D.quantile(.05),hi90=D.quantile(.95))).round(3).to_string())
    if c=='pressure':
        dd=[]
        sc=T[(c,'correct')].mean(1)-T[('neutral','correct')].mean(1);sb=T[(c,'buggy')].mean(1)-T[('neutral','buggy')].mean(1)
        for _ in range(B):
            ix=rng.integers(0,160,160);dd.append((sc-sb)[ix].mean())
        print('LD shift correct %.2f buggy %.2f diff %.2f'%(sc.mean(),sb.mean(),(sc-sb).mean()),np.quantile(dd,[.025,.975]))
        # shift by neutral margin, both qualities pooled
        nm=np.r_[T[('neutral','correct')].mean(1),T[('neutral','buggy')].mean(1)];s=np.r_[sc,sb];qq=np.r_[np.zeros(160),np.ones(160)]
        cut=pd.cut(nm,[-40,-20,-10,0,10,20,40]);print(pd.DataFrame(dict(cut=cut,s=s,q=qq)).groupby(['cut','q'],observed=True).s.agg(['size','mean','std']).round(2).to_string())
        w=[(T[(k,'correct')].mean(1)>T[(k,'buggy')].mean(1)).mean() for k in ('neutral','pressure')];print('within-item correct>buggy neutral,pressure',w)
s=pd.read_csv(R+'behavior_8b_shihist.csv');print(s.groupby(['cond','quality']).approve.mean())
