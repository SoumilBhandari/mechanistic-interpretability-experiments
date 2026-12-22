import sys; sys.dont_write_bytecode=True
sys.path.insert(0,"/private/tmp/claude-501/s/417230943690/scratchpad")
from sim import *
def h2(q):
    a,b=S.ci_of(q,.05),S.ci_of(q,.1); return "loss" if a[1]<0 else "gain" if a[0]>0 else "preserved" if b[0]>-.02 and b[1]<.02 else "inconclusive"
def two(a):
    kind,lam,shape,n=a; rng=np.random.default_rng([7,n]); ld,X,mask=world(rng,kind,lam,shape,2.,1.)
    h=S.decide(S.read(ld,X,mask,boot=400,seed=n))["h1_pass"]
    g=np.random.default_rng(n); wi=S.boot_weights(g,28,400); ws=S.boot_weights(g,20,400)
    raw=h2(S.dauc_of(S.dauc_kernels(ld),wi,ws))
    D=(ld[0]-ld[1]).mean((2,3)); c=ld.copy(); c[0]-=(.5*(D[:,0]+D[:,1:].mean(1)))[:,None,None,None]
    cen=h2(S.dauc_of(S.dauc_kernels(c),wi,ws))
    d=(ld[0]-ld[1]).mean(3); it=np.einsum("bi,ig,bg->b",wi,d[:,0]-d[:,1:].mean(1),ws)/560; ic=S.ci_of(it,.05)
    lic=raw if raw not in("loss","gain") else raw if (ic[1]<0 if raw=="loss" else ic[0]>0) else "undet"
    return h,raw,cen,lic
if __name__=="__main__":
    # exact invariance: noiseless constant shift, P = F + c
    ld,X,m=world(np.random.default_rng(0),"const",0,"graded",2.,1.); ld[0]=ld[1]-6.
    print("exact const shift dAUC",float(S.dauc_of(S.dauc_kernels(ld),np.ones((1,28)),np.ones((1,20)))[0]),"unique LD share",len(np.unique(ld[1]))/ld[1].size)
    with Pool(8) as p:
      for shape in("graded","step"):
       for lam in(.5,1.):
        for kind in("const","unif_b","unif_c","crit","crit_eqmean","meanonly","harsh"):
          o=[x for x in p.map(two,[(kind,lam,shape,n) for n in range(300)]) if x[0]]
          f=lambda j:" ".join(f"{k[:5]} {np.mean([x[j]==k for x in o]):.2f}" for k in("preserved","loss","gain","inconclusive","undet"))
          print(f"{shape:6} {lam} {kind:11} n{len(o)} RAW {f(1)} || CENTRED {f(2)} || LICENSED {f(3)}",flush=True)
