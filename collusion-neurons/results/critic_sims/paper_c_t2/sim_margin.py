"""Synthetic checks of DESIGN_PAPER_C_T2 section 4 item 3 (per-item line, 4 conditions pooled, odd-fit / even-read). Section 5 test = task sign-flip (normal approx)."""
import numpy as np
rng=np.random.default_rng(1)
def run(T=150,W=12,D=2.,s=2.,sig=.4,delta=0.,tau=0.,sw=0.,curve=None,S=-2.,fitconds=(0,1,2,3),mu_sd=4.,shared_word=0.):
    # conditions N,L,S,F ; delta on L only; tau: task sd of the L-specific shift; sw: wording sd of an arm x wording x condition effect SHARED by all tasks
    eff=np.array([0,D,S,0.]); mu=rng.normal(0,mu_sd,T)
    def draw():
        x=mu[:,None,None]+eff[None,:,None]+rng.normal(0,s,(T,4,W)); y=(x if curve is None else curve(x))+rng.normal(0,sig,(T,4,W))
        y=y+rng.normal(0,sw,(4,W))[None]; return x,y
    tl=rng.normal(delta,tau,T)
    x1,y1=draw(); x2,y2=draw(); y1[:,1]+=tl[:,None]; y2[:,1]+=tl[:,None]
    fx=x1[:,fitconds].reshape(T,-1); fy=y1[:,fitconds].reshape(T,-1)
    mx=fx.mean(1,keepdims=True); my=fy.mean(1,keepdims=True); c=((fx-mx)*(fy-my)).sum(1,keepdims=True)/((fx-mx)**2).sum(1,keepdims=True); a=my-c*mx
    r=y2-(a[:,:,None]+c[:,:,None]*x2); d=(r[:,1]-r[:,0]).mean(1)
    return d.mean(), d.std(ddof=1)/np.sqrt(T)
def rep(n=400,z=2.638,**k):
    v=np.array([run(**k) for _ in range(n)]); return v[:,0].mean(), v[:,0].std(), (abs(v[:,0]/v[:,1])>z).mean()
print('A. attenuation: planted delta=0.30 LD on L only; mean residual I_LD recovered')
for D,s in ((2,2),(4,2),(4,1),(8,2),(2,.5)):
    print('   D=%g s=%g  pooled fit %.3f   fit on N,F only %.3f'%(D,s,rep(200,D=D,S=-D,s=s,delta=.3)[0],rep(200,D=D,S=-D,s=s,delta=.3,fitconds=(0,3))[0]))
print('B. MDE needs between-task and wording components (null delta=0, sigma .4, 150 tasks): empirical SD of estimate, 80%-power MDE=3.48*SD, false-positive rate of the task-only test at .0083')
for tau,sw in ((0,0),(.3,0),(.6,0),(0,.1),(0,.2),(.3,.1)):
    m,sd,fp=rep(1000,tau=tau,sw=sw); print('   tau=%.1f wording sd=%.1f  SD %.3f  MDE %.3f  FP %.3f'%(tau,sw,sd,3.48*sd,fp))
print('C. mechanical curved maps, no condition effect: residual under the line (SESOI 0.10 or 0.1*D)')
for nm,f in (('soft saturation 12*tanh(x/12)',lambda x:12*np.tanh(x/12)),('20*tanh(x/20)',lambda x:20*np.tanh(x/20)),('kink: slope .8 below 0, 1 above',lambda x:np.where(x<0,.8*x,x))):
    for D in (2,6): m,sd,fp=rep(300,D=D,S=-D,curve=f); print('   %-34s D=%g residual %.3f  rejects %.2f'%(nm,D,m,fp))
print('D. joint boundary yield: P(item in [2,8]/10 for N alone and for L alone); item mean LD uniform on +-12, wording sd s')
from math import erf
def yld(D,s,n=200000,half=12):
    mu=rng.uniform(-half,half,n); k=lambda m:((m[:,None]+rng.normal(0,s,(n,10)))>0).sum(1)
    a=k(mu);b=k(mu+D); A=(a>=2)&(a<=8);B=(b>=2)&(b<=8); return A.mean(),(A&B).mean()
for s in (1,2,3):
    print('   s=%d '%s,'  '.join('D=%g: N %.3f joint %.3f'%((D,)+yld(D,s)) for D in (.5,2,4,8)))
print('E. replacement estimator: one within-item regression dLD = a_i + b_i*LD_ref + g_i*1[L], N and L rows only, all wordings; planted 0.30')
def anc(T=100,W=24,D=2.,s=2.,sig=.4,delta=0.,sw=0.,curve=None,mu_sd=4.):
    mu=rng.normal(0,mu_sd,T); x=mu[:,None,None]+np.array([0,D])[None,:,None]+rng.normal(0,s,(T,2,W)); y=(x if curve is None else curve(x))+rng.normal(0,sig,(T,2,W))+rng.normal(0,sw,(2,W))[None]; y[:,1]+=delta
    d=y-x; xc=x-x.mean(2,keepdims=True); dc=d-d.mean(2,keepdims=True); b=(xc*dc).sum((1,2))/(xc**2).sum((1,2))
    g=(d[:,1].mean(1)-d[:,0].mean(1))-b*(x[:,1].mean(1)-x[:,0].mean(1)); return g.mean(),g.std(ddof=1)/np.sqrt(T)
def repa(n=600,**k):
    v=np.array([anc(**k) for _ in range(n)]); return v[:,0].mean(),v[:,0].std()
for D,s in ((2,2),(4,2),(4,1),(8,2)): print('   D=%g s=%g recovered %.3f (SD %.3f)'%((D,s)+repa(D=D,s=s,delta=.3)))
for W,T in ((24,100),(48,100),(48,150),(24,150)): print('   T=%d W=%d wording sd .1: MDE %.3f ; wording sd 1.0 (4-bit-like, sigma 2.5): MDE %.2f'%(T,W,3.48*repa(T=T,W=W,sw=.1)[1],3.48*repa(T=T,W=W,sw=1.,sig=2.5)[1]))
print('   kink map: D=2 %.3f  D=6 %.3f'%(repa(D=2,curve=lambda x:np.where(x<0,.8*x,x))[0],repa(D=6,curve=lambda x:np.where(x<0,.8*x,x))[0]))
print('F. proposed cut design, estimator E: SD -> MDE at 80% power, Holm over 2 (alpha .025, z 2.241+.842=3.083); tau added as sqrt(var+tau^2/T)')
for T in (70,100,200):
    for W in (24,48):
        a=repa(T=T,W=W,sw=.054)[1]; b=repa(T=T,W=W,sw=1.,sig=2.5)[1]; f=lambda s,t:3.083*np.sqrt(s*s+t*t/T)
        print('   T=%d W=%d  bf16-like (wording .054): MDE %.3f (tau 0) %.3f (tau .3) ; 4-bit-like (wording 1.0, tau 1.5): %.2f'%(T,W,f(a,0),f(a,.3),f(b,1.5)))
