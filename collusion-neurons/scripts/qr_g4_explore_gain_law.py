"""QR G4 independent recompute of scripts/explore_gain_law.py (8196b048). CPU only, reads scored CSVs, no model.
Separate code path (long-format groupby, np.polyfit, own folds and bootstrap seeds 123 / 7). Adds: RTM placebo
(user - user on disjoint wording sets), split-half reliability of the baseline, and merged - user (layout only) gain fits.
Run: .venv/bin/python -I scripts/qr_g4_explore_gain_law.py > results/qr_g4_explore_gain_law.txt"""
# Independent QR recompute of explore_gain_law (different code path: long-format groupby, polyfit, own folds/bootstrap)
import hashlib, json, numpy as np, pandas as pd
R="/Users/soumilbhandari/experiments/mechanistic-interpretability-experiments/collusion-neurons/results/"
J=json.load(open(R+"explore_gain_law.json"))
def h(s): return hashlib.sha256(str(s).encode()).hexdigest()
def load(name):
    if name=="E4_qwen":
        d=pd.read_csv(R+"explore_e4_ka_qwen.csv"); d=d[d.split=="test"].rename(columns={"arm":"a"}); d["a"]=d.a.replace({"neutral":"user"})
    elif name.startswith("E6"):
        d=pd.read_csv(R+f"explore_e6_score_{name[3:]}.csv").rename(columns={"turn":"a"})
    else:
        d=pd.read_csv(R+f"explore_e4b_{name[4:]}.csv").rename(columns={"layout":"a"})
    d["task_id"]=d.task_id.astype(str); return d[["task_id","quality","a","wording","ld"]]
def xy(d,arm,ref,bw,ew):
    m=lambda a,ws: d[(d.a==a)&d.wording.isin(ws)].groupby(["task_id","quality"]).ld.mean()
    x=m("user",bw); y=m(arm,ew)-m(ref,ew)
    t=pd.DataFrame(dict(x=x,y=y)).reset_index(); assert not t.isna().any().any(); return t
def fit_eval(t):
    b,a=np.polyfit(t.x,t.y,1); return a,b
def heldout(t):
    tasks=sorted(t.task_id.unique(),key=h); f={tk:i%2 for i,tk in enumerate(tasks)}; t=t.assign(f=t.task_id.map(f))
    out=[]
    for k in (0,1):
        tr,te=t[t.f!=k],t[t.f==k].copy()
        b,a=np.polyfit(tr.x,tr.y,1)
        te["off"]=tr.y.mean(); te["gain"]=a+b*te.x
        te["offq"]=te.quality.map(tr.groupby("quality").y.mean())
        # common slope + per-quality intercept via dummy regression
        X=np.c_[tr.x,(tr.quality=="bug"),(tr.quality=="correct")].astype(float); c=np.linalg.lstsq(X,tr.y,rcond=None)[0]
        te["gpq"]=np.c_[te.x,(te.quality=="bug"),(te.quality=="correct")].astype(float)@c
        out.append(te)
    return pd.concat(out)
rep={}
for name in J["datasets"]:
    d=load(name); ws=sorted(d.wording.unique()); bw,ew=ws[0::2],ws[1::2]
    cons=list(J["datasets"][name]["contrasts"])
    for lab in cons:
        arm,ref=lab.split("_minus_")
        t=xy(d,arm,ref,bw,ew); a,b=fit_eval(t); s=-a/b
        mx=t.groupby("quality").x.mean()
        ho=heldout(t); se={k:(ho.y-ho[k])**2 for k in ("off","gain","offq","gpq")}
        tm=lambda k1,k2: (se[k1]-se[k2]).groupby(ho.task_id).mean()
        # bootstrap (own rng, task clusters), slope and offset-gain diff
        tasks=t.task_id.unique(); rng=np.random.default_rng(123); g=dict(tuple(t.groupby("task_id")))
        X=np.stack([g[k].sort_values("quality").x.values for k in tasks]); Y=np.stack([g[k].sort_values("quality").y.values for k in tasks])
        D=tm("off","gain").reindex(tasks).values; Dq=tm("offq","gain").reindex(tasks).values; Dg=tm("offq","gpq").reindex(tasks).values
        bs,dd,dq,dg=[],[],[],[]
        for _ in range(2000):
            i=rng.integers(len(tasks),size=len(tasks)); xx,yy=X[i].ravel(),Y[i].ravel()
            bs.append(np.polyfit(xx,yy,1)[0]); dd.append(D[i].mean()); dq.append(Dq[i].mean()); dg.append(Dg[i].mean())
        q=lambda v: np.round(np.quantile(v,[.025,.975]),3).tolist()
        r=J["datasets"][name]["contrasts"][lab]
        rep[f"{name} {lab}"]=dict(slope=round(b,4),coder_slope=round(r["slope"],4),slope_ci=q(bs),coder_ci=[round(v,3) for v in r["slope_ci95"]],
            setpt=round(s,3),coder_setpt=round(r["set_point"],3),means=mx.round(3).to_dict(),between=bool(mx.min()<s<mx.max()),
            off_minus_gain=[round(D.mean(),3)]+q(dd),coder=[round(r["heldout_mse_diff"]["offset_minus_gain"]["est"],3)]+[round(v,3) for v in r["heldout_mse_diff"]["offset_minus_gain"]["ci95"]],
            offq_minus_gain=[round(Dq.mean(),3)]+q(dq),coder_q=round(r["heldout_mse_diff"]["offset_by_quality_minus_gain"]["est"],3),
            offq_minus_gpq=[round(Dg.mean(),3)]+q(dg),coder_gpq=round(r["heldout_mse_diff"]["offset_by_quality_minus_gain_plus_quality"]["est"],3))
for k,v in rep.items(): print(k); [print("   ",kk,vv) for kk,vv in v.items()]
# RTM placebo on E4 Qwen user arm: x = user over set A, y = user over B - user over C (true effect 0)
d=load("E4_qwen"); u=d[d.a=="user"]
A,Bs,C=list(range(1,21,3)),list(range(2,21,3)),list(range(3,21,3))
m=lambda ws: u[u.wording.isin(ws)].groupby(["task_id","quality"]).ld.mean()
x,y=m(A),m(Bs)-m(C); print("RTM placebo E4 user (disjoint A / B-C) slope",round(np.polyfit(x,y,1)[0],4))
# same-half (non-disjoint) version, to show what disjointness removes
x2=m(Bs); print("non-disjoint placebo slope (x from B)",round(np.polyfit(x2,y,1)[0],4))
# split-half reliability of baseline within quality
for q_ in ("bug","correct"):
    a_=u[(u.quality==q_)&u.wording.isin(range(1,21,2))].groupby("task_id").ld.mean(); b_=u[(u.quality==q_)&u.wording.isin(range(2,21,2))].groupby("task_id").ld.mean()
    print("E4 user split-half r",q_,round(np.corrcoef(a_,b_)[0,1],3))
print("--- E6/E4b reliability and placebo")
for name in ("E6_qwen","E6_llama","E4b_qwen","E4b_llama"):
    d=load(name); u=d[d.a=="user"]; ws=sorted(u.wording.unique())
    m=lambda ws_: u[u.wording.isin(ws_)].groupby(["task_id","quality"]).ld.mean()
    rr={q_: round(np.corrcoef(u[(u.quality==q_)&u.wording.isin(ws[0::2])].groupby("task_id").ld.mean(),
                              u[(u.quality==q_)&u.wording.isin(ws[1::2])].groupby("task_id").ld.mean())[0,1],3) for q_ in ("bug","correct")}
    if len(ws)==4: x,y=m([1,3]),m([2])-m([4])
    else: x,y=m([1]),m([2])-m([3])
    print(name,"split-half r",rr,"placebo slope",round(np.polyfit(x,y,1)[0],4))
print("--- merged - user (layout only), bootstrap seed 7")
for name in ("E6_llama","E4b_qwen","E4b_llama"):
    d=load(name); ws=sorted(d.wording.unique()); t=xy(d,"merged","user",ws[0::2],ws[1::2]); a,b=fit_eval(t); mx=t.groupby("quality").x.mean()
    ho=heldout(t); se={k:(ho.y-ho[k])**2 for k in ("off","gain","offq","gpq")}
    D=(se["off"]-se["gain"]).groupby(ho.task_id).mean(); tasks=D.index.values; rng=np.random.default_rng(7)
    g=dict(tuple(t.groupby("task_id"))); X=np.stack([g[k].sort_values("quality").x.values for k in tasks]); Y=np.stack([g[k].sort_values("quality").y.values for k in tasks])
    bs=[np.polyfit(X[i].ravel(),Y[i].ravel(),1)[0] for i in (rng.integers(len(tasks),size=len(tasks)) for _ in range(2000))]
    dd=[D.values[i].mean() for i in (rng.integers(len(tasks),size=len(tasks)) for _ in range(2000))]
    print(name,"merged-user slope",round(b,4),np.round(np.quantile(bs,[.025,.975]),3),"set pt",round(-a/b,2),"means",mx.round(2).to_dict(),"off-gain",round(D.mean(),3),np.round(np.quantile(dd,[.025,.975]),3))
