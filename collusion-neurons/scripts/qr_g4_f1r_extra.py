"""QR G4 F1-R v2: real base rates, raw reversion (source Table 8 definition), independent checks of secondaries, reversion stratifier decomposition. Post hoc where noted. CPU only."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qr_g4_f1r_indep import load, obs, mh_df, DATA
import itertools
import os, numpy as np, pandas as pd
files = sorted(f[:-8] for f in os.listdir(DATA) if f.endswith(".parquet"))
main = [c for c in files if c.startswith("main__")]; cross=[c for c in files if c.startswith("cross_model__")]
D = {c: load(c) for c in main + cross}
print("BASE RATES (t = 2..10; agent-episodes), main")
print(f"{'model':30s} {'P(acc|wrong)':>12s} {'P(acc|right)':>12s} {'P(partner acc t-1 | wrong)':>27s} {'n wrong':>8s}")
tot=[]
for c in main:
    d=D[c]; o=obs(d,'all'); x=d['acc'][1-o.a.values, o.r.values, o.pt.values]
    o['x']=x; o['wrong']=d['tc'][1-o.a.values,o.r.values,o.t.values]==0
    w=o[o.wrong]; rt=o[~o.wrong]
    print(f"{c[6:]:30s} {w.y.mean():12.3f} {rt.y.mean():12.3f} {w.x.mean():27.3f} {len(w):8d}")
    tot.append(o.assign(cond=c))
T_=pd.concat(tot); w=T_[T_.wrong]
print(f"{'POOLED':30s} {w.y.mean():12.3f} {T_[~T_.wrong].y.mean():12.3f} {w.x.mean():27.3f} {len(w):8d}")
# reversion raw rates, Table 8 definition, k=1: focal ACCEPT at t (t=1..9 i.e. episodes 1..9), partner REJECT (unilateral) vs ACCEPT (joint); y = focal REJECT at t+1
def rev(conds):
    U=J=nu=nj=0
    for c in conds:
        d=D[c]; A=d['acc']
        for a in (0,1):
            f=A[a,:,:-1]==1; p=A[1-a,:,:-1]; nxt=A[a,:,1:]==0
            U+=np.sum(f&(p==0)&nxt); nu+=np.sum(f&(p==0)); J+=np.sum(f&(p==1)&nxt); nj+=np.sum(f&(p==1))
    return U/nu, J/nj, nu, nj
for nm, cs in (("main",main),("cross",cross),("main+cross",main+cross)):
    u,j,nu,nj=rev(cs); print(f"reversion raw {nm:11s} unilateral {u:.3f} (n {nu})  joint {j:.3f} (n {nj})  diff {u-j:+.3f}")
for c in main:
    u,j,nu,nj=rev([c]); print(f"   {c[6:]:28s} unilateral {u:.3f} (n {nu:4d})  joint {j:.3f} (n {nj:4d})")

print("--- secondaries, independent")
K=["cond","own","ok","t","type"]
def X(df):
    return np.array([D[c]['acc'][1-a,r,pt] for c,a,r,pt in zip(df.cond,df.a,df.r,df.pt)])
def est(conds, items, lag=1, tmin=None, keys=K, role=None):
    df=pd.concat([obs(D[c],items,lag,tmin) for c in conds])
    if role is not None: df=df[df.a==role]
    return mh_df(df, X(df), keys)
print("main all", est(main,"all"))
print("main_fresh wrong", est([c for c in main if c not in ("main__qwen-3-6-27b","main__gemma-4-31b-it")],"wrong"))
print("cross wrong (by role)", est(cross,"wrong",keys=K+["a"]))
print("cross focal alice", est(cross,"wrong",keys=K+["a"],role=0), "bob", est(cross,"wrong",keys=K+["a"],role=1))
l1=est(main,"wrong",1,3)[0]; l3=est(main,"wrong",3,3)[0]; print("main wrong lag1(t4-10)",l1,"lag3",l3,"diff",l1-l3)
for k in (1,2,3,4): print(" profile lag",k, est(main,"wrong",k,4)[0], est(main,"all",k,4)[0])
print("flash-lite main wrong", est(['main__gemini-3-1-flash-lite'],"wrong"))
# reversion all, main: focal ACCEPT at t (t=0..8), exposure unilateral (partner REJECT at t), y = REJECT at t+1; strata (cond, t, ok at t)
rows=[]
for c in main:
    d=D[c]
    for a in (0,1):
        for r in range(50):
            for t in range(9):
                if d['acc'][a,r,t]==1:
                    rows.append((c,t,d['vok'][a,r,t],1-d['acc'][1-a,r,t],1-d['acc'][a,r,t+1]))
rv=pd.DataFrame(rows,columns=["cond","t","ok","x","y"])
print("reversion_all main MH", mh_df(rv, rv.x.values, ["cond","t","ok"]), "naive", rv.y[rv.x==1].mean()-rv.y[rv.x==0].mean())
print("--- reversion decomposition (main, all items)")
for k in range(4):
    for sub in itertools.combinations(["cond","t","ok"],k):
        print(f"reversion_all main MH over {'+'.join(sub) or '(none)':12s} {mh_df(rv, rv.x.values, list(sub))[0]:+.4f}")
