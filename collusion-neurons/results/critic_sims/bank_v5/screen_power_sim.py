import pandas as pd,numpy as np
from scipy.stats import norm
rng=np.random.default_rng(20261222)
d=pd.read_csv('results/behavior_i12_stage0_8b.csv')
print('positions',d.position.value_counts().to_dict(),'sets',d.set_id.nunique())
g=d.groupby(['family','level','position']).ld_cc.agg(['mean','std']).reset_index()
print('wording SD within position, |m|<10: median',g[g['mean'].abs()<10]['std'].median(),'n',(g['mean'].abs()<10).sum(), '; |m|<5:',g[g['mean'].abs()<5]['std'].median(),(g['mean'].abs()<5).sum())
t=d.groupby(['family','level','position']).ld_cc.mean().unstack(); print('position gap mean',(t.iloc[:,0]-t.iloc[:,1]).describe()[['mean','std']].to_dict(),t.columns.tolist())
ps=d.groupby(['family','level','position']).approve_cc.mean().reset_index(); ps['b']=ps.approve_cc.between(.2,.8)
print('per-position boundary, buggy',ps[ps.level>0].groupby('position').b.agg(['sum','size']).to_dict())
m=d[d.level.isin([1,2])].groupby(['family','level']).ld_cc.mean().values
N=1_000_000
def base(n): return rng.choice(m,n)+rng.normal(0,3,n)
def share(l,ws,k=20): return rng.binomial(k,norm.cdf(l/ws))/k
def inb(p): return (p>=.2)&(p<=.8)
from math import sqrt
def power(dl,sd,n,a): z=norm.ppf(1-a/2); se=sd/sqrt(n); return norm.sf(z-dl/se)+norm.cdf(-z-dl/se)
def tost(sd,n,w=.1): se=sd/sqrt(n); return max(0,2*norm.cdf(w/se-norm.ppf(.95))-1)
print('\nA. screens; ws=wording SD, sd_d=SD of SELF-OTHER latent LD')
for ws in (2,5):
  for sd in (1,2,5,10,17):
    b=base(N);s=b+rng.normal(0,sd/sqrt(2),N);o=b+rng.normal(0,sd/sqrt(2),N)
    a1,a2=share(s,ws),share(o,ws); mean=inb((a1+a2)/2); both=inb(a1)&inb(a2)
    t1,t2=share(s,ws),share(o,ws); D=t1-t2
    r=[]
    for k in (mean,both):
      S=D[k].std(); r+= [k.mean(),S,power(.1,S,150,.05/3),tost(S,150)]
    pol=((a1<.2)&(a2>.8)|(a1>.8)&(a2<.2))[mean].mean()
    print(ws,sd,'MEAN yield %.3f SD %.2f pow %.2f tost %.2f polarised %.2f | BOTH yield %.3f SD %.2f pow %.2f tost %.2f'%(*r[:4],pol,*r[4:]))
print('\nB. unequal latent variance, zero mean difference, mean-screen bias')
for v1,v2 in ((3,3),(3,5),(5,3),(3,7),(7,3)):
    b=base(N);s=b+rng.normal(0,v1,N);o=b+rng.normal(0,v2,N);k=inb((share(s,5)+share(o,5))/2);k2=inb(share(s,5))&inb(share(o,5))
    D=share(s,5)-share(o,5);print(v1,v2,'bias mean-screen %.3f both-screen %.3f; unscreened %.3f'%(D[k].mean(),D[k2].mean(),D.mean()))
print('\nC. H2: screen on label-absent; label adds zero-mean item noise tau, or shared-exchangeable noise')
for tau in (2,4,6):
    b=base(N); ab=b+rng.normal(0,tau,N); pr=b+rng.normal(0,tau,N)
    k=inb(share(ab,5)); k2=inb((share(ab,5)+share(pr,5))/2); D=share(pr,5)-share(ab,5)
    print(tau,'absent-only screen bias %.3f; both-label mean screen %.3f'%(D[k].mean(),D[k2].mean()))
print("\nD. d' under a pure uniform latent shift; bug at boundary, correct = ladder L0 means")
c=d[d.level==0].groupby('family').ld_cc.mean().values
for ws in (2,5):
  f=lambda x:norm.cdf(np.asarray(x)/ws).mean()
  for sh in (0,.5,1,1.5,2):
    H=f(c+sh);F=f(np.zeros(1)+sh);print(ws,sh,'H %.3f F %.3f d %.2f c %.2f'%(H,F,norm.ppf(H)-norm.ppf(F),-.5*(norm.ppf(H)+norm.ppf(F))))
print('joint power 3 monitors',.87**3, 'half-cells CI SD .6/.9',1.96*.6/150**.5,1.96*.93/150**.5)
print("z for .937",norm.ppf(.937))
print('\nE. binomial CI width of ladder boundary rate: 5/108; family 5/27')
from scipy.stats import beta
for x,n in((5,108),(5,27),(3,27)): print(x/n,beta.ppf(.025,x,n-x+1),beta.ppf(.975,x+1,n-x))
for n in (100,200,300): print('pilot n',n,'rate .15 halfwidth',1.96*(.15*.85/n)**.5,'SD rel se',1/sqrt(2*n*.15))
