# proposed D3 rules: move = as registered; kill = not moved and 95% CI inside +-.10. margins U(-T,T)
import numpy as np
rg=np.random.default_rng(3);G=20;B=600
def one(U,mu,sig,T):
    m=rg.uniform(-T,T,U);nI=U//2;it=np.arange(U)%nI;d=rg.normal(mu,.75*abs(mu),nI)[it]
    ld=np.stack([(m+sh*d)[:,None,None]+rg.normal(0,sig,(1,G,1))+rg.normal(0,.47,(U,1,1))+rg.normal(0,1.05,(U,G,2)) for sh in(1.,0.)])
    A=(ld>0).mean(3);D=A[0]-A[1];wi=np.vstack([np.ones(nI),rg.multinomial(nI,np.ones(nI)/nI,B)])[:,it].astype(float);ws=np.vstack([np.ones(G),rg.multinomial(G,np.ones(G)/G,B)]).astype(float)
    q=np.einsum('bu,ug,bg->b',wi,D,ws)/(wi.sum(1)*G);p=2*min((q[1:]<=0).mean(),(q[1:]>=0).mean());l,u=np.percentile(q[1:],[2.5,97.5])
    pos=(ld[0]>0).mean((0,1))-(ld[1]>0).mean((0,1))
    mv=p<.025 and abs(q[0])>=.05 and (np.sign(D.mean(0))==np.sign(q[0])).sum()>=15 and all(np.sign(pos)==np.sign(q[0]))
    return q[0],(u-l)/2,mv,abs(q[0])<.05,(not mv) and l>-.10 and u<.10
print('T U mu sig | RD hw move old_pointkill new_kill')
for T in(10,15):
  for U in(24,48,96):
    for mu in(0,-1.5,-2.8,-5.6):
      for s in(.48,1.):
        print(T,U,mu,s,np.round(np.array([one(U,mu,s,T) for _ in range(500)],float).mean(0),3))
