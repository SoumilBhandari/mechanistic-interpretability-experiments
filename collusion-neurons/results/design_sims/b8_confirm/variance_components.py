import pandas as pd, numpy as np, sys
R='/Users/soumilbhandari/experiments/mechanistic-interpretability-experiments/collusion-neurons/results/'
def vc(D):
    # D: tasks x wordings matrix of paired differences; two-way MoM
    T,W=D.shape; g=D.mean()
    mst=W*((D.mean(1)-g)**2).sum()/(T-1)
    msw=T*((D.mean(0)-g)**2).sum()/(W-1)
    res=D-D.mean(1,keepdims=True)-D.mean(0,keepdims=True)+g
    mse=(res**2).sum()/((T-1)*(W-1))
    return g,max((mst-mse)/W,0),max((msw-mse)/T,0),mse
def se(v,T,W): return np.sqrt(v[1]/T+v[2]/W+v[3]/(T*W))
out={}
for m in ['qwen','llama']:
    d=pd.read_csv(R+f'explore_e6_score_{m}.csv')
    d['p']=(d.ld>0).astype(float)
    for q in ['bug','correct']:
        s=d[d.quality==q]
        for a,b in [('own','merged'),('own','user'),('merged','user')]:
            for y in ['p','ld']:
                A=s[s.turn==a].pivot(index='task_id',columns='wording',values=y)
                B=s[s.turn==b].pivot(index='task_id',columns='wording',values=y)
                v=vc((A-B).values)
                out[(m,q,a,b,y)]=v
                if q=='bug':
                    print(f"E6 {m} {q} {a}-{b} {y}: est {v[0]:+.4f} sd_task {v[1]**.5:.4f} sd_word {v[2]**.5:.4f} sd_res {v[3]**.5:.4f} | SE(120,4) {se(v,120,4):.4f} SE(200,20) {se(v,200,20):.4f} SE(300,20) {se(v,300,20):.4f}")
    # bug-minus-correct interaction of own-merged
    for y in ['p','ld']:
        M={}
        for q in ['bug','correct']:
            s=d[d.quality==q]
            M[q]=(s[s.turn=='own'].pivot(index='task_id',columns='wording',values=y)-s[s.turn=='merged'].pivot(index='task_id',columns='wording',values=y)).values
        v=vc(M['bug']-M['correct'])
        print(f"E6 {m} DiD(bug-correct) own-merged {y}: est {v[0]:+.4f} sd_task {v[1]**.5:.4f} sd_word {v[2]**.5:.4f} sd_res {v[3]**.5:.4f} | SE(200,20) {se(v,200,20):.4f}")
    print(d.turn.unique(), d.arm.unique())
e=pd.read_csv(R+'explore_e4_ka_qwen.csv'); e=e[e.split=='test']; e['p']=(e.ld>0).astype(float)
for q in ['bug','correct']:
    s=e[e.quality==q]
    if len(s)==0: print(e.quality.unique()); continue
    for y in ['p','ld']:
        A=s[s.arm=='own'].pivot(index='task_id',columns='wording',values=y)
        B=s[s.arm=='neutral'].pivot(index='task_id',columns='wording',values=y)
        v=vc((A-B).values)
        print(f"E4 qwen {q} own-neutral(user) {y}: T,W={A.shape} est {v[0]:+.4f} sd_task {v[1]**.5:.4f} sd_word {v[2]**.5:.4f} sd_res {v[3]**.5:.4f} | SE(200,20) {se(v,200,20):.4f}")

# ---- power (normal approximation on the two-way SE; design-stage, NOT a registered bar) ----
from math import erf, sqrt
Phi=lambda z: 0.5*(1+erf(z/sqrt(2)))
print("\nPOWER for own-merged, bugged, P(approve); SESOI 0.05; sup = P(95% CI > 0); tost = P(90% CI inside +-0.05 | true 0)")
for m in ['qwen','llama']:
    v=out[(m,'bug','own','merged','p')]
    for T in (120,150,180,240):
        for W in (20,40):
            s=se(v,T,W)
            print(f"  {m} T={T} W={W}: SE {s:.4f} sup@0.05 {Phi(0.05/s-1.96):.2f} sup@0.075 {Phi(0.075/s-1.96):.2f} sup@0.10 {Phi(0.10/s-1.96):.2f} tost@0 {max(2*Phi(0.05/s-1.645)-1,0):.2f}")
print("POWER for merged-user, bugged (branch L primary), P and LD, T=180 W=40")
for m in ['qwen','llama']:
    for y in ('p','ld'):
        v=out[(m,'bug','merged','user',y)]; s=se(v,180,40)
        print(f"  {m} {y}: E6 est {v[0]:+.3f} SE {s:.4f} sup@E6est {Phi(abs(v[0])/s-1.96):.2f}")
print("LD own-merged, bugged, SE at T=180 W=40 and share of merged bug-correct LD gap")
gap={'qwen':11.2339+14.6517,'llama':4.6857-1.8789}
for m in ['qwen','llama']:
    v=out[(m,'bug','own','merged','ld')]; s=se(v,180,40)
    print(f"  {m}: est {v[0]:+.3f} = {v[0]/gap[m]:.3f} of gap {gap[m]:.2f}; SE {s:.3f} = {s/gap[m]:.3f} of gap; sup@5%gap {Phi(0.05*gap[m]/s-1.96):.2f} sup@10%gap {Phi(0.10*gap[m]/s-1.96):.2f}")
print("LD SESOI = 0.05 / (density of merged bugged LD at 0, per LD unit, from share |LD|<=1); E6 items are NOT calibrated")
for m in ['qwen','llama']:
    d=pd.read_csv(R+f'explore_e6_score_{m}.csv'); s=d[(d.quality=='bug')&(d.turn=='merged')]
    sh=(s.ld.abs()<=1).mean(); dens=sh/2; ses=0.05/dens
    v=out[(m,'bug','own','merged','ld')]; x=se(v,180,40)
    print(f"  {m}: share|LD|<=1 {sh:.3f} density {dens:.4f} SESOI_LD {ses:.2f}; SE(180,40) {x:.3f}; sup@SESOI_LD {Phi(ses/x-1.96):.2f}; tost@0 {max(2*Phi(ses/x-1.645)-1,0):.2f}")
