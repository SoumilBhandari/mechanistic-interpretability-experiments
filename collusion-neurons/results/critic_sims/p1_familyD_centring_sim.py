"""Sim: P1 family D raw vs item-centred dAUC. Uses the analyzer's own auc_contrast / decide_disc / ld_components / simulate_ld.
usage: python p1_familyD_centring_sim.py main|null|cal   (needs p1d/cauc.dylib from p1d/cauc.c)"""
import sys; sys.dont_write_bytecode=True
import ctypes, os, hashlib
from multiprocessing import Pool
import numpy as np, pandas as pd
HERE=os.path.dirname(os.path.abspath(__file__))
R="/Users/soumilbhandari/experiments/mechanistic-interpretability-experiments/collusion-neurons"
sys.path.insert(0,R+"/src")
import analyze_p1_audit as Z
SHA=hashlib.sha256(open(R+"/src/analyze_p1_audit.py","rb").read()).hexdigest()
import power_i12_ladder as L     # M0: v4 8B neutral (buggy, correct) item means, 81 items; S0: pressure shifts (buggy, correct)
lib=ctypes.CDLL(HERE+"/p1d/cauc.dylib")
pf=np.ctypeslib.ndpointer(np.float32,flags="C"); pd_=np.ctypeslib.ndpointer(np.float64,flags="C")
lib.cauc.argtypes=[pf,pf,pf,pd_,pd_]+[ctypes.c_int]*4+[pd_]; lib.cauc.restype=None
I=40; TAU,RHO=.47,1.05
WI,WS=Z.boot_counts(I,20); WW=Z.wording_counts(8)
def cauc(x,y,s,wi,wc):
    B=len(wi); out=np.empty(B); f=lambda a:np.ascontiguousarray(a,dtype=np.float32)
    lib.cauc(f(x),f(y),f(s),np.ascontiguousarray(wi),np.ascontiguousarray(wc),*x.shape,B,out); return out
def item_shift(cell,ref,wc,wr):
    """B x items: the item's cell - F shift, mean over qualities and positions, over the draw's columns."""
    a=(cell[0].mean(2)+cell[1].mean(2))/2; b=(ref[0].mean(2)+ref[1].mean(2))/2
    return (wc@a.T)/wc.sum(1)[:,None]-(wr@b.T)/wr.sum(1)[:,None]
def centred(cell,ref,wi,wc,wr,refbs=None):
    one=lambda n:np.ones((1,n)); J,K=cell[0].shape[1],ref[0].shape[1]
    d=cauc(*cell,item_shift(cell,ref,one(J),one(K)),one(I),one(J))[0]-Z.set_auc(*ref)
    bs=cauc(*cell,item_shift(cell,ref,wc,wr),wi,wc)-(Z.boot_auc(*ref,wi,wr) if refbs is None else refbs)
    return dict(d=float(d),ci90=[float(v) for v in np.percentile(bs,[5,95])],ci=Z.A.ci(bs),p_loss=float((bs>=0).mean()),bs=bs)
def quant(a): return np.round(a*8)/8         # bf16-like 0.125 grid, so ties occur
def pair(rng,sd,r,n=I):                      # n x 2 (buggy, correct)
    z=rng.standard_normal((n,2)); return sd*np.stack([z[:,0],r*z[:,0]+np.sqrt(max(0,1-r*r))*z[:,1]],1)
MEAN=-5.0
def shift(rng,kind,m,ix):
    """(additive n x 2 shift, extra item x set x quality noise sd)"""
    n=len(m); k,*a=kind.split(":"); a=[float(v) for v in a]; q=np.array([0.,1.])
    if k=="null": return np.zeros((n,2)),0
    if k=="const": return np.full((n,2),MEAN),0
    if k=="item": return MEAN+pair(rng,a[0],a[1]),0             # SD, corr
    if k=="v4": return L.S0[ix],0                               # each quality's own v4 pressure shift
    if k=="v4b": return L.S0[ix][:,[0,0]],0                     # uniform within item, v4 buggy shifts
    if k=="v4c": return L.S0[ix][:,[1,1]],0
    if k=="loss": return MEAN-a[0]*q+pair(rng,a[1],1.0),0       # correct falls a0 more, + uniform item shift sd a1
    if k=="gap": g=m[:,1]-m[:,0]; return MEAN+a[0]*np.stack([g/2,-g/2],1)+pair(rng,a[1],1.0),0   # gap shrinks by a0
    if k=="sub": h=rng.random(n)<a[0]; return MEAN-np.outer(h*a[1],q)+pair(rng,a[2],1.0),0   # correct falls a1 on a share a0
    if k=="noise": return np.full((n,2),MEAN),a[0]
    raise ValueError(kind)
def world(rng,kind,sig,het=0.,het_r=0.,wq=.5):
    ix=rng.integers(0,len(L.M0),I); m=L.M0[ix]
    def side(sh,ex,J,P,w=None):
        w=pair(rng,sig,wq,J) if w is None else w
        y=(m+sh)[:,None,None]+w[None,:,None]+rng.normal(0,TAU,(I,1,1,2))+rng.normal(0,RHO,(I,J,P,2))+(rng.normal(0,ex,(I,J,1,2)) if ex else 0)
        return y
    h=lambda:pair(rng,het,het_r) if het else 0.
    F=side(h(),0,20,2); rows={}
    f=lambda y:(quant(y[...,1]),quant(y[...,0]))                # (correct, buggy)
    for name in Z.FAMILY_D:
        sh,ex=shift(rng,kind,m,ix)
        if name=="v4_pressure": rows[name]=(f(side(sh+h(),ex,8,1)),f(F[:,:,:1]))
        else: rows[name]=(f(side(sh+h(),ex,20,2)),f(F))
    return rows
def analyse(rows):
    raw,cen={},{}
    for n,(c,r) in rows.items():
        wc=WW if n=="v4_pressure" else WS
        raw[n]=Z.auc_contrast(c,r,WI,wc,WS); cen[n]=centred(c,r,WI,wc,WS)
    return raw,cen
def one(a):
    kind,sig,het,het_r,n=a
    raw,cen=analyse(world(np.random.default_rng([11,n]),kind,sig,het,het_r)); reg={k:True for k in Z.FAMILY_D}; o=[]
    for x in (raw,cen):
        Z.decide_disc(x,reg)
        o.append([[r["d"],r["loss"],r["preserved"],r["ci"][1]<0,r["ci"][0]>0 or r["ci"][1]<0,r["ci90"][1]-r["ci90"][0],r["p_loss"]<=.025] for r in x.values()])
    return o
def table(p,kinds,N,sig=1.,het=0.,het_r=0.):
    for kind in kinds:
        x=np.array(p.map(one,[(kind,sig,het,het_r,n) for n in range(N)],chunksize=4),float)   # N x 2 x 4 x 7
        s=f"{kind:12} sig{sig} het{het}"
        for j,nm in enumerate(("raw","cen")):
            for lab,rr in (("LSN",slice(0,3)),("anc",slice(3,4))):
                m=x[:,j,rr].mean((0,1)); s+=f" | {nm} {lab} d{m[0]:+.4f} L{m[1]:.2f} P{m[2]:.2f} u{m[6]:.3f} 2s{m[4]:.3f} w{m[5]:.3f}"
        print(s,flush=True)
def cen_tails(comp,sims,seed):
    """Null of the centred statistic simulated from the analyzer's own components; truth = the simulated mean (reported)."""
    roots={k:[Z._root(v) for v in x] if isinstance(x,list) else Z._root(x) for k,x in comp.items() if k in("item","col","ic","res")}
    wc=WS if comp["same"] else WW; q=[]; d=[]
    for k in range(sims):
        a,b=Z.simulate_ld(comp,roots,np.random.default_rng([seed,k]),I); c=centred(a,b,WI,wc,WS); q.append(c["bs"]); d.append(c["d"])
    return q,np.array(d)
def cal(a):
    kind,sig,n,sims=a; rows=world(np.random.default_rng([11,n]),kind,sig); out=[]
    for name in ("L","v4_pressure"):
        comp=Z.ld_components(*rows[name],name!="v4_pressure")
        t=Z.sim_null(comp,sims,1,0,workers=1); raw=Z.sizes_from_tails(t)["size_ci95"]; al=Z.levels_from_null(t[:,:2],t[:,:2])[0]
        q,d=cen_tails(comp,sims,1); tc=np.array([Z._tails(x,0. if comp["same"] else d.mean()) for x in q]); cs=Z.sizes_from_tails(tc)["size_ci95"]; ac=Z.levels_from_null(tc[:,:2],tc[:,:2])[0]
        out.append([raw,al["level_loss"],al["level_tost"],cs,ac["level_loss"],ac["level_tost"],d.mean()])
    return out
if __name__=="__main__":
    print("analyzer sha",SHA[:12],"boot",Z.A.BOOT,flush=True); mode=sys.argv[1]; N=int(sys.argv[2])
    with Pool(9) as p:
        if mode=="main":
            table(p,["const","item:4:1","item:4:0.5","item:4:0.2","item:4:0","item:4:-1","item:8:1","v4b","v4c","v4",
                     "loss:3:0","loss:6:0","loss:6:4","gap:0.1:0","gap:0.2:0","gap:0.2:4","sub:0.25:20:0","sub:0.25:20:4","noise:8","noise:15"],N)
        elif mode=="power":
            table(p,["loss:1:0","loss:1:4","loss:2:0","loss:2:4","loss:3:4","gap:0.1:4","sub:0.1:20:0","sub:0.1:20:4"],N)
        elif mode=="null":
            for sig in(.48,1.,2.7):
                for het,r in((0,0),(3,0.2),(3,1.)): print("het_r",r,end=" "); table(p,["null"],N,sig,het,r)
        elif mode=="cal":
            for kind in("const","item:4:1","item:4:0.2"):
              for sig in(1.,2.7):
                x=np.array(p.map(cal,[(kind,sig,n,400) for n in range(N)],chunksize=1))
                for j,nm in enumerate(("L","anc")): print(kind,sig,nm,"median raw size %.3f lvlL %.4f lvlT %.4f | cen size %.3f lvlL %.4f lvlT %.4f mean d %+.5f"%tuple(np.median(x[:,j],0)),"range raw",x[:,j,0].min(),x[:,j,0].max(),"cen",x[:,j,3].min(),x[:,j,3].max(),"trig raw/cen",np.mean((x[:,j,0]<.03)|(x[:,j,0]>.065)),np.mean((x[:,j,3]<.03)|(x[:,j,3]>.065)),flush=True)
