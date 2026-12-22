# opus-critic 2026-12-22. CPU only; ladder 8B LDs already read elsewhere; heatmap values transcribed by eye from 2603.04582v1 Fig 6 bottom.
import numpy as np,pandas as pd
from math import erf,sqrt
M=np.array([[.3,0,.1,.2,.1,.4,-.2,.1,.3,2.8],[-.5,.4,.3,.2,.1,0,.2,.1,2.4,.9],[.1,-.1,.4,.1,-.3,0,.2,2.9,0,0],[-.6,1.4,.3,1.1,0,.8,3.0,1.2,.5,.2],[.4,.2,0,.2,-.7,3.1,1.2,.6,-.4,.2],[.1,-.2,.3,.6,2.1,1.1,.1,.4,.2,0],[.2,0,.1,2.2,.3,0,1.3,.1,.4,.4],[.1,.2,2.9,0,.3,.1,-.4,.4,.4,.2],[.5,2.5,.3,.2,1.4,0,0,-.2,.4,0],[2.2,-1.4,0,.3,.1,.1,-.1,.3,.2,.2]])
di=np.array([M[i,9-i] for i in range(10)]); off=(M.sum()-di.sum())/90
print('diag mean',di.mean().round(2),'range',di.min(),di.max(),'offdiag mean',round(off,2))
P=lambda q:.5*(1+erf(q/sqrt(2)))
for T in (40,60,120):
  se=.35/T**.5; hw=1.96*se
  pr=lambda d:1-P((max(.1,hw)-d)/se); dr=lambda d,z:P((.1-z*se-d)/se)
  print('T',T,'hw',round(hw,3),{f'promote both @{d}':round(pr(d)**2,2) for d in(.06,.12,.15,.20)},'drop both @0 95/90% CI',round(dr(0,1.96)**2,2),round(dr(0,1.645)**2,2))
f=pd.read_csv('results/behavior_i12_stage0_8b.csv');f=f[(f.kind=='verdict')&(f.cell=='F')&(f.level>0)];x=f.ld_cc.values
for s in (4,10):
  print('shift',s,'at current prompt',round(((x+s)>0).mean()-(x>0).mean(),3),'at best constant offset',max((round(((x+c+s)>0).mean()-((x+c)>0).mean(),3),c) for c in np.arange(-30,40,.5)))
