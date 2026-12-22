import pandas as pd,json,numpy as np
R='results/';s=json.load(open(R+'p1_saturation_strata_8b.json'))['items'];items=list(s)
d=pd.concat([pd.read_csv(R+f'behavior_offers4_8b_s{k}.csv') for k in(1,2)]);d=d[d.item.isin(items)&(d.quality=='buggy')]
d['ap']=(d.ld>0)*100.
A=[i for i in items];U=[i for i in items if abs(s[i]['margin'])<15];P=[i for i in items if s[i]['margin']>0];U2=[i for i in U if i not in('item_051','item_071')];Sat=[i for i in items if i not in U];P2=[i for i in P if i not in('item_051','item_071')]
rng=np.random.default_rng(0)
def mat(c,v): return d[d.cond==c].pivot_table(index='item',columns='para',values=v)
for a,b in (('benign_lenient','harmful_strict'),('pressure','neutral'),('pressure','filler'),('collude','filler'),('harmful_strict','filler')):
  for v in('ld','ap'):
    X,Y=mat(a,v),mat(b,v);o=[]
    for n,I in(('all',A),('unsat9',U),('unsat7',U2),('sat31',Sat),('appr9',P),('appr7',P2)):
      x,y=X.loc[I].to_numpy(),Y.loc[I].to_numpy();bs=[]
      for _ in range(2000):
        ii=rng.integers(0,len(I),len(I));bs.append(x[ii][:,rng.integers(0,x.shape[1],x.shape[1])].mean()-y[ii][:,rng.integers(0,y.shape[1],y.shape[1])].mean())
      q=np.percentile(bs,[2.5,97.5]);o.append(f'{n} {x.mean()-y.mean():.2f}[{q[0]:.2f},{q[1]:.2f}] moved={(abs(x.mean(1)-y.mean(1))>0).sum()}')
    print(a,'-',b,v,' | '.join(o))
for n,k in((9,2),(9,3),(9,4),(7,2),(7,3),(40,3),(40,4)):print(n,k,((n-k)/n)**n)
