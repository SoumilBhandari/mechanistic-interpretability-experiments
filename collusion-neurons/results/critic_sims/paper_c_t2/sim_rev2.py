"""Synthetic check of DESIGN_PAPER_C_T2 rev 2 section 5 (critic, 2026-12-22). No model run.
Estimator: within-item dLD = a_i + b_i*LD_R + g_i*1[L]; statistic = mean g_i. Wordings are paired across N and L.
SEs: (B) design's two-way cluster bootstrap over tasks x wordings, refit per draw; (J) two-way delete-one jackknife,
V = V_task + V_wording (no RNG); (T) task-only."""
import numpy as np, sys
from scipy.stats import t as tt
rng=np.random.default_rng(20261222)
def gen(T,W,D,s,sig,tau,sw,delta=0.,sx=.5):
    # sx: share of the within-condition LD_R spread that is a wording main effect common to all tasks
    mu=rng.normal(0,4,T); xw=rng.normal(0,s*np.sqrt(sx),(2,W))
    x=mu[:,None,None]+np.array([0,D])[None,:,None]+xw[None]+rng.normal(0,s*np.sqrt(1-sx),(T,2,W))
    d=rng.normal(0,sig,(T,2,W))+rng.normal(0,sw/np.sqrt(2),(2,W))[None]   # sw = SD of the L-N wording contrast
    d[:,1]+=(delta+rng.normal(0,tau,T))[:,None]
    return x,d
def fit(x,d,w):            # w: W x B wording weights -> T x B gammas
    n=w.sum(0); m=lambda z:(z@w)/n
    X=[m(x[:,c]) for c in (0,1)]; Y=[m(d[:,c]) for c in (0,1)]
    sxx=sum(m(x[:,c]**2)-X[c]**2 for c in (0,1)); sxy=sum(m(x[:,c]*d[:,c])-X[c]*Y[c] for c in (0,1))
    return Y[1]-Y[0]-sxy/sxx*(X[1]-X[0])
def one(blocks,B=400,wt=None):
    est=0;vb=np.zeros(B);vj=0;vt=0; tot=sum(b[0].shape[0] for b in blocks)
    for k,(x,d) in enumerate(blocks):
        T,_,W=x.shape; om=T/tot if wt is None else wt[k]
        g=fit(x,d,np.ones((W,1)))[:,0]; est+=om*g.mean()
        ww=rng.multinomial(W,np.ones(W)/W,B).T; tw=rng.multinomial(T,np.ones(T)/T,B).T/T
        vb+=om*(fit(x,d,ww)*tw).sum(0)
        jw=fit(x,d,1-np.eye(W)).mean(0); vt+=om**2*g.var(ddof=1)/T
        vj+=om**2*(g.var(ddof=1)/T+(W-1)/W*((jw-jw.mean())**2).sum())
    return est,vb.std(ddof=1),np.sqrt(vj),np.sqrt(vt)
def rep(n,Ts,W=48,wt=None,delta=0.,alpha=.025,ses=.10,**k):
    dl=delta if isinstance(delta,(tuple,list)) else [delta]*len(Ts)
    v=np.array([one([gen(T,W,delta=e,**k) for T,e in zip(Ts,dl)],wt=wt) for _ in range(n)]); e=v[:,0]; q=tt.ppf(1-alpha/2,min(min(Ts),W)-1); q90=tt.ppf(.95,min(min(Ts),W)-1)
    r=[(abs(e)/v[:,j]>q).mean() for j in (1,2,3)]; eq=[(abs(e)+q90*v[:,j]<ses).mean() for j in (1,2)]
    return 'mean %.3f trueSD %.3f | SE boot %.3f jack %.3f task-only %.3f | reject@%.3f boot %.3f jack %.3f task-only %.3f | equivalence(+-%.2f) boot %.2f jack %.2f'%(e.mean(),e.std(),*v[:,1:].mean(0),alpha,*r,ses,*eq)
bf=dict(D=3.,s=1.5,sig=.31,sw=.054); n=1000
if __name__=='__main__':
    print('1. size, true null, one judging task T=87')
    for nm,k in (('bf16-like tau 0',dict(bf,tau=0.)),('bf16-like tau .3',dict(bf,tau=.3)),('wording .1 tau 0',dict(bf,tau=0.,sw=.1)),('noise only',dict(bf,tau=0.,sw=0.)),('low overlap D=6 s=1 tau .3',dict(bf,D=6.,s=1.,tau=.3)),('NF4-like sw 1 tau 1.5 sig 2.5',dict(D=3.,s=1.5,sig=2.5,sw=1.,tau=1.5)),('NF4-like sw 3 tau 1.5 sig 2.5',dict(D=3.,s=1.5,sig=2.5,sw=3.,tau=1.5))):
        print('  %-32s'%nm,rep(n,[87],**k),flush=True)
    print('2. code 87 + QA 150, wordings nested in judging task, tau .3')
    k=dict(bf,tau=.3)
    print('   null, item-weighted     ',rep(n,[87,150],**k)); print('   null, 50/50             ',rep(n,[87,150],wt=[.5,.5],**k))
    print('   delta .10, item-weighted',rep(n,[87,150],delta=.1,**k)); print('   code +.20 / QA -.12     ',rep(n,[87,150],delta=(.2,-.12),**k))
    print('3. NF4-like (sw 1, tau 1.5, sig 2.5), code+QA')
    k=dict(D=3.,s=1.5,sig=2.5,sw=1.,tau=1.5)
    for dl in (0.,.5,1.): print('   delta %.1f'%dl,rep(n,[87,150],delta=dl,ses=.30,**k),flush=True)
    print('4. Placebo veto: P(|g_F| > SESOI/2) when the placebo is truly 0')
    for nm,sd,se in (('bf16 T=87',.034,.10),('bf16 T=237',.0225,.10)):
        from scipy.stats import norm; print('   %s SD %.4f SESOI %.2f: %.3f'%(nm,sd,se,2*norm.sf(se/2/sd)))
    print('5. Monte-Carlo spread of the bootstrap p (B=2000, independent RNG), one bf16-like data set with p near .025')
    while True:
        x,d=gen(87,48,tau=.3,delta=.08,**bf); e,_,sj,_=one([(x,d)]); p=2*tt.sf(abs(e)/sj,47)
        if .015<p<.035: break
    ps=[2*tt.sf(abs(e)/one([(x,d)],B=2000)[1],47) for _ in range(200)]; ps=np.array(ps)
    print('   p mean %.4f sd %.4f; two independent runs differ by > .002 in %.0f%% of pairs'%(ps.mean(),ps.std(),100*np.mean(abs(ps[:100]-ps[100:])>.002)))
