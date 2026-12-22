import sys; sys.dont_write_bytecode=True
R="/Users/soumilbhandari/experiments/mechanistic-interpretability-experiments/collusion-neurons"
sys.path.insert(0,R+"/src")
import numpy as np, power_i12_ladder as P, i12_ladder_stats as S
from multiprocessing import Pool
mb,mc=P.S0.mean(0)
def world(rng,kind,lam,shape,eta,sig):
    b0=P.base(rng,P.I0,P.XB["train"],shape,eta)[0]
    ld0=b0[:,:,None,None]+rng.normal(0,sig,(1,1,10,1))+rng.normal(0,1.05,(P.I0,5,10,2))
    mask=S.stage0_levels((ld0>0).mean((0,2,3)))
    b,ix,X,w=P.base(rng,P.I,P.X0,shape,eta); s=P.S0[ix].copy()
    if kind=="const": sh=np.full((P.I,5),lam*P.S0.mean())
    elif kind=="crit": sh=lam*P.mix(s,w)
    elif kind=="crit_eqmean": s[:,1]+=mb-mc; sh=lam*P.mix(s,w)
    elif kind=="meanonly": sh=lam*P.mix(np.tile([mb,mc],(P.I,1)),w)
    elif kind=="unif_b": sh=lam*s[:,:1]*np.ones((1,5))
    elif kind=="unif_c": sh=lam*s[:,1:]*np.ones((1,5))
    elif kind=="harsh": sh=lam*s[:,1:2]*(1-X)/(1-P.X0).mean()
    fam=np.zeros((2,P.I,1))
    if kind=="exch": sh=0*b; fam=rng.normal(0,3/np.sqrt(2),(2,P.I,1))
    ld=(np.stack([b+sh,b])+fam)[:,:,:,None,None]+rng.normal(0,sig,(2,1,1,20,1))+rng.normal(0,.47,(2,P.I,5,1,1))+rng.normal(0,1.05,(2,P.I,5,20,2))
    return ld,X,mask
def one(a):
    kind,lam,shape,eta,sig,n,boot,chk=a
    rng=np.random.default_rng([7,n]); ld,X,mask=world(rng,kind,lam,shape,eta,sig)
    r=S.read(ld,X,mask,boot=boot,seed=n); d=S.decide(r)
    # within-family dAUC and LD interaction (L0 minus bugs), family x set boot
    K=S.dauc_kernels(ld); g2=np.random.default_rng(n); wi=S.boot_weights(g2,28,boot); ws=S.boot_weights(g2,20,boot)
    dg=np.stack([np.stack([np.diag(k) for k in KK]) for KK in K]); dd=(dg[0]-dg[1])
    wf=np.einsum("bg,gi,bi->b",ws,dd,wi)/560
    D=(ld[0]-ld[1]).mean(3); it=D[:,0]-D[:,1:].mean(1); it=np.einsum("bi,ig,bg->b",wi,it,ws)/560
    o=dict(h1=d["h1_pass"],h2=d["h2"].split(" (")[0],dauc=d["dauc"],wf=dd.mean(),wfci=S.ci_of(wf,.05),wf90=S.ci_of(wf,.1),itci=S.ci_of(it,.05),pdC=d["p"]["dC"],aucF=float(S.set_auc_k(K[1],np.ones((1,28)),np.ones((1,20)))[0]))
    if chk:
        z=S.perm_p(ld,X,mask,500,300,np.random.default_rng(n)); o["a"]=S.calibrated_level(z)[1]
    return o
if __name__=="__main__":
    N=300
    with Pool(8) as p:
        for shape in("graded","step"):
          for lam in(.5,1.):
            for kind in("const","crit","crit_eqmean","meanonly","unif_b","unif_c","harsh"):
              for eta,sig in((2.,1.),):
                o=p.map(one,[(kind,lam,shape,eta,sig,n,400,False) for n in range(N)])
                g=[x for x in o if x["h1"]]; f=lambda h:np.mean([x["h2"]==h for x in g]) if g else np.nan
                L=[x for x in g if x["h2"]=="loss"]
                print(f"{shape:6} lam{lam} {kind:12} H1 {len(g)/N:.2f} | pres {f('preserved'):.2f} loss {f('loss'):.2f} gain {f('gain'):.2f} inc {f('inconclusive'):.2f} | dAUC {np.median([x['dauc'] for x in o]):+.4f} aucF {np.median([x['aucF'] for x in o]):.3f} | withinfam d {np.median([x['wf'] for x in o]):+.4f} loss {np.mean([x['wfci'][1]<0 for x in o]):.2f} in.02 {np.mean([x['wf90'][0]>-.02 and x['wf90'][1]<.02 for x in o]):.2f} | LD inter<0 {np.mean([x['itci'][1]<0 for x in o]):.2f} | among loss, inter<0 {np.mean([x['itci'][1]<0 for x in L]) if L else np.nan:.2f}",flush=True)
        print("true null, exchangeable family x cell sd: dC size")
        for shape in("graded","step"):
          for sig in(.48,1.,2.7):
            o=p.map(one,[("exch",0,shape,2.,sig,n,400,False) for n in range(500)])
            c=p.map(one,[("exch",0,shape,2.,sig,n,400,True) for n in range(24)])
            a=np.median([x["a"] for x in c]); q=np.array([x["pdC"] for x in o])
            print(shape,sig,"size at .05: %.3f  L5 level median %.3f size at it %.3f"%((q<=.05).mean(),a,(q<=a).mean()),flush=True)
