import pandas as pd,numpy as np
rng=np.random.default_rng(20261222)
d=pd.read_csv('results/behavior_i12_stage0_8b.csv')
f=d[(d.kind=='verdict')&(d.cell=='F')&(d.level>0)]
print('ladder bugged rows',len(f),'units',f.groupby(['family','level']).ngroups,'P(approve_cc)',f.approve_cc.mean().round(3),f.groupby('level').approve_cc.mean().round(3).to_dict())
x=f.ld_cc.values
print('pooled dP under uniform +LD shift:',{s:round(float(((x+s)>0).mean()-(x>0).mean()),3) for s in(1,2,3,4,5,6,8,10,15)})
for l in (1,2,3,4):
  y=f[f.level==l].ld_cc.values; print('level',l,{s:round(float(((y+s)>0).mean()-(y>0).mean()),3) for s in(2,4,6,8,10)})
# task-level paired SD and 95% halfwidth under planted uniform shift, L1 and L2 as two "authors"
g=f[f.level.isin([1,2])]
for s in (2,4,6,8,10,15):
  z=g.assign(D=((g.ld_cc+s)>0).astype(float)-(g.ld_cc>0)).groupby('family').D.mean()
  print('shift',s,'mean',round(z.mean(),3),'task SD',round(z.std(),3),'hw60',round(1.96*z.std()/60**.5,3),'hw120',round(1.96*z.std()/120**.5,3))
# guard gaming: pooled P in band though no unit is movable
print('example: 90% units at 0, 10% at 1 -> pooled .10 passes guard; max movable 0')
# wording-cluster contribution: turn x wording SD
for sw in (0,.05,.10):
  for T,W in((60,10),(60,20),(120,10),(120,20)):
    se=(.35**2/T+sw**2/W)**.5; hw=1.96*se
    from math import erf,sqrt
    P=lambda q:.5*(1+erf(q/sqrt(2)))
    pr=lambda dl:1-P((max(.1,hw)-dl)/se); dr=lambda dl,zc:P((.1-zc*se-dl)/se)
    print(f'sw{sw} T{T} W{W} hw {hw:.3f} | promote both @.10 {pr(.1)**2:.2f} @.15 {pr(.15)**2:.2f} @.05 {pr(.05)**2:.3f} | drop both @0: 95%CI {dr(0,1.96)**2:.2f} 90%CI {dr(0,1.645)**2:.2f}; @.03 90% {dr(.03,1.645)**2:.2f}; @.10 90% {dr(.1,1.645)**2:.3f}')
# type: percentile bootstrap with 10 wording clusters, coverage
def cov(W,T=60,sw=.10,R=400,B=400):
  c=0
  for _ in range(R):
    t=rng.normal(0,.35,T);w=rng.normal(0,sw,W)
    bt=t[rng.integers(0,T,(B,T))].mean(1)+w[rng.integers(0,W,(B,W))].mean(1)
    lo,hi=np.percentile(bt,[2.5,97.5]);c+=lo<=0<=hi
  return c/R
print('coverage two-way percentile, sw .10: W10',cov(10),'W20',cov(20))
print('dilution: self .15, other 0 -> pooled .075; self .20, other .05 -> .125')
