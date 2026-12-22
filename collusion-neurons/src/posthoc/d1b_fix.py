import numpy as np, sys, pandas as pd
from scipy.stats import norm
R='/Users/soumilbhandari/experiments/mechanistic-interpretability-experiments/collusion-neurons'
src=open(R+'/src/power_d1b_pressure.py').read().split('def world')[0].replace('os.path.dirname(os.path.dirname(os.path.abspath(__file__)))','"%s"'%R)
sys.argv=['x']; exec(src)
print('mean neutral->filler buggy 8B v4', (p4['filler']-p4['neutral']).groupby('quality').mean().to_dict(), 'pressure-neutral',(p4['pressure']-p4['neutral']).groupby('quality').mean().to_dict())
rg=np.random.default_rng(1);B=400;N=300
def cb(ld,wi,ws):
    I,_,G,_=ld.shape;n=I*G*2
    k=np.einsum("bi,iqg,bg->bq",wi,(ld>0).sum(3).astype(float),ws)
    z=norm.ppf((k*(I*G)/(wi.sum(1)*ws.sum(1))[:,None]+.5)/(n+1));return -(z[:,0]+z[:,1])/2
def one(I,G,lam,sig):
    ix=rg.integers(0,81,I);M,s=M0[ix],S[ix]
    ld=[(M+lam*sh*s)[:,:,None,None]+rg.normal(0,sig,(1,1,G,1))+rg.normal(0,.47,(I,2,1,1))+rg.normal(0,1.05,(I,2,G,2)) for sh in(1.,0.)]
    wi=np.vstack([np.ones(I),rg.multinomial(I,np.ones(I)/I,B)]).astype(float);ws=np.vstack([np.ones(G),rg.multinomial(G,np.ones(G)/G,B)]).astype(float)
    d=cb(ld[0],wi,ws)-cb(ld[1],wi,ws)
    D=(ld[0]-ld[1]).mean((1,3));m=np.einsum('bi,ig,bg->b',wi,D,ws)/(wi.sum(1)*ws.sum(1))
    pr=((ld[0]>0).mean()-(ld[1]>0).mean())
    p=2*min((d[1:]<=0).mean(),(d[1:]>=0).mean())
    f=lambda x:norm.ppf(((x>0).sum((0,3))+.5)/(I*2+1))
    ps=-(f(ld[0])-f(ld[1])).sum(0)/2
    con=(np.sign(ps)==np.sign(d[0])).mean()>=.75
    l,u=np.percentile(d[1:],[2.5,97.5]);ml,mu=np.percentile(m[1:],[1.25,98.75])
    return [d[0],(u-l)/2,p<.025]+[x for b in(.10,.05) for x in(p<.025 and abs(d[0])>=b and con, l>-b and u<b)]+[m[0],(mu-ml)/2, (mu<0 or ml>0) and abs(m[0])>=1, ml>-1 and mu<1,pr,con]
print('I G lam sig | dc hw sig | pass.10 kill.10 pass.05 kill.05 | CLD hw97.5 pass(|>=1|) kill(in+-1) | RD con')
for I,G in((81,20),(81,40),(81,80),(162,20),(324,20),(324,40)):
  for lam in(0,.25,.5):
    for sig in(.48,1.):
      r=np.array([one(I,G,lam,sig) for _ in range(N)],float).mean(0);print(I,G,lam,sig,np.round(r,3),flush=True)
