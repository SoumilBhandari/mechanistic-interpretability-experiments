# kill rules, and item-pair correlation; effect sizes in LD; uniform margins
import numpy as np
rg=np.random.default_rng(2);G=20;B=600
def one(U,mu,sig,pair):
    m=rg.uniform(-10,10,U)
    nI=U//2 if pair else U; it=np.arange(U)%nI
    d=rg.normal(mu,.75*abs(mu),nI)[it]
    ld=np.stack([(m+sh*d)[:,None,None]+rg.normal(0,sig,(1,G,1))+rg.normal(0,.47,(U,1,1))+rg.normal(0,1.05,(U,G,2)) for sh in(1.,0.)])
    A=(ld>0).mean(3);D=A[0]-A[1]
    wi=np.vstack([np.ones(nI),rg.multinomial(nI,np.ones(nI)/nI,B)])[:,it].astype(float);ws=np.vstack([np.ones(G),rg.multinomial(G,np.ones(G)/G,B)]).astype(float)
    q=np.einsum('bu,ug,bg->b',wi,D,ws)/(wi.sum(1)*G)
    p=2*min((q[1:]<=0).mean(),(q[1:]>=0).mean());l,u=np.percentile(q[1:],[2.5,97.5])
    mv=p<.025 and abs(q[0])>=.05 and (np.sign(D.mean(0))==np.sign(q[0])).sum()>=15
    return q[0],(u-l)/2,mv,abs(q[0])<.05,l>-.05 and u<.05,l>-.10 and u<.10, abs(q[0])<.05 and (l<=-.10 or u>=.10)
print('U mu sig pair | RD hw move pointkill CIkill.05 CIkill.10 pointkill-but-CI-reaches-.10')
for U in(24,48,96):
  for mu in(0,-1,-2,-5):
    for pair in(0,1):
      print(U,mu,.48,pair,np.round(np.array([one(U,mu,.48,pair) for _ in range(400)],float).mean(0),3))
