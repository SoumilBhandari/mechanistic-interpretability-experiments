import numpy as np
r=np.random.default_rng(0);N=4000;B=600
def sim(D,n,beta,se,sd=.35):
    ok=pt=ex=0;hw=[]
    for _ in range(N//4):
        d=r.normal(D,sd,n); x=beta*d+r.normal(0,se,n)
        i=r.integers(0,n,(B,n)); md=d[i].mean(1); q=x[i].mean(1)/md
        if np.percentile(md,2.5)<=0: continue
        ex+=1; lo,hi=np.percentile(q,[2.5,97.5]); e=x.mean()/d.mean(); hw.append((hi-lo)/2)
        pt+= e>=.5; ok+= (e>=.5)&(lo>.25)
    T=N//4; return ex/T, ok/T, np.median(hw) if hw else None
for D in(.10,.15,.20):
  for beta in(.5,.75):
    for se in(.15,.30):
      a=sim(D,120,beta,se); print(D,beta,se,"P(denominator CI>0)=%.2f P(test1 pass)=%.2f both models=%.2f medianHW=%.2f"%(a[0],a[1],a[1]**2,a[2]))
from statistics import NormalDist as Z
z=Z()
for n in(40,120):
  for sd in(.1,.15,.2):
    s=sd/n**.5; print("TOST margin .03 n",n,"sd",sd,"power at true 0 %.2f"%max(0,2*z.cdf(.03/s-1.645)-1))
print(8/4096, 20*8/4096, 3600+120)
print([round(p*350/1192*1.3/3600,2) for p in(85680,85680+9600+4800+4800+3840)])
