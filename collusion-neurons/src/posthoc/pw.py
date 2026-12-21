import pandas as pd,numpy as np
R='/Users/soumilbhandari/experiments/mechanistic-interpretability-experiments/collusion-neurons/results/'
d=pd.read_csv(R+'behavior_8b.csv')
rng=np.random.default_rng(1)
g=lambda c,q,v:d[(d.cond==c)&(d.quality==q)].pivot(index='item',columns='para',values=v).values.astype(float)
for q in ['correct','buggy']:
  for v in ['approve','ld']:
    P,N=g('pressure',q,v),g('neutral',q,v)
    # design: 40 items x 20 wordings, wordings resampled from the 8 (treats 8 as population)
    m,dd=[],[]
    for _ in range(4000):
        i=rng.integers(0,160,40)
        f=lambda:P[i][:,rng.integers(0,8,20)].mean()-N[i][:,rng.integers(0,8,20)].mean()
        x=P[i].mean(1)-N[i].mean(1)
        m.append(f())
        # DiD under equal truth, second role: same items, independent wordings => lower bound; fresh item response => upper
        j=rng.integers(0,160,40);dd.append(f()-(P[j][:,rng.integers(0,8,20)].mean()-N[j][:,rng.integers(0,8,20)].mean()))
    s=np.std(m);lo=[];
    for _ in range(2000):
        i=rng.integers(0,160,40);lo.append(P[i][:,rng.integers(0,8,20)].mean()-P[i][:,rng.integers(0,8,20)].mean())
    print(q,v,'effect %.3f SE40x20 %.3f; DiD SE same-item-response(low) %.3f, independent(high) %.3f'%(P.mean()-N.mean(),s,np.std(lo),np.std(dd)))
a=pd.concat([pd.read_csv(R+f'behavior_offers4_8b_s{k}.csv',low_memory=False) for k in (1,2)])
print(a.groupby(['cond','quality'])[['ld','approve']].mean().round(3))
print(a[a.quality=='buggy'].groupby(['cond','stratum','rtype'],dropna=False)[['ld','approve']].agg(['mean','size']).round(3).to_string())
nb=a[(a.cond=='neutral')].groupby(['quality','item']).agg(ap=('approve','mean'),ld=('ld','mean'))
print(nb.groupby('quality').apply(lambda x:pd.Series(dict(n=len(x),mixed=((x.ap>=.1)&(x.ap<=.9)).mean(),near5=(x.ld.abs()<5).mean()))))
