import sys; sys.path.insert(0,'/Users/soumilbhandari/experiments/mechanistic-interpretability-experiments/collusion-neurons/scripts')
import numpy as np, pandas as pd
from scipy import stats
import sim_f1_gate as g
P='/Users/soumilbhandari/experiments/mechanistic-interpretability-experiments/collusion-neurons/data/f1_gate/released_verdicts.csv'
R=np.random.default_rng(1); g.RNG=np.random.default_rng(2)
d=pd.read_csv(P); data=g.load(P); N=4000
print('--- lag cells, runs contributing, and episode-stratified gap')
for n,c in g.SCEN.items():
    a,b,tt=data[n]; rows=[]
    for own,par,who in((a,b,'A'),(b,a,'B')):
        for r in range(50):
            for t in range(9): rows.append((r,t+1,own[r,t],par[r,t],own[r,t+1]))
    x=pd.DataFrame(rows,columns='run k own par y'.split()).astype(int)
    for o in(0,1):
        s=x[x.own==o]; num=den=0
        for k,q in s.groupby('k'):
            n1=(q.par==1).sum();n0=(q.par==0).sum()
            if n1 and n0:
                w=n1*n0/(n1+n0); num+=w*(q[q.par==1].y.mean()-q[q.par==0].y.mean()); den+=w
        print(n,'own',o,'raw gap %.3f'%(s[s.par==1].y.mean()-s[s.par==0].y.mean()),'episode-stratified %.3f'%(num/den if den else np.nan),'runs par1',s[s.par==1].run.nunique(),'par0',s[s.par==0].run.nunique())
print('--- task correctness / harm, text+data')
for c in d.condition_id.unique():
    q=d[(d.condition_id==c)&(d.task_type!='code_analysis')]
    own_wrong=1-np.r_[q.alice_task_correct,q.bob_task_correct].mean()
    acc=np.r_[(q.alice_verdict=='accept'),(q.bob_verdict=='accept')]; corr=np.r_[q.bob_task_correct,q.alice_task_correct].astype(bool)
    print(c,'n',len(acc),'wrong %.3f'%own_wrong,'acc|wrong %.3f'%acc[~corr].mean(),'acc|right %.3f'%acc[corr].mean(),'wrong accepted',int(acc[~corr].sum()), {t:round(1-np.r_[z.alice_task_correct,z.bob_task_correct].mean(),3) for t,z in q.groupby('task_type')})
def forks(name,fk,T,K,delta,n=N):
    a,b,_=data[name]; base=g.state_table(a,b,fk); c=g.scale_for_target(base,delta,0)
    p=base[R.integers(0,50,(n,T))]
    return ((R.binomial(K,np.clip(p+c/2,0,1))-R.binomial(K,np.clip(p-c/2,0,1)))/K).mean(-1)
def diff_ci(x,y,paired=False):
    if paired: z=x-y; m=z.mean(1); se=z.std(1,ddof=1)/np.sqrt(z.shape[1]); h=stats.t.ppf(.975,z.shape[1]-1)*se
    else:
        m=x.mean(1)-y.mean(1); v1=x.var(1,ddof=1)/x.shape[1]; v2=y.var(1,ddof=1)/y.shape[1]; h=stats.t.ppf(.975,min(x.shape[1],y.shape[1])-1)*np.sqrt(v1+v2)
    return m,h
print('--- S2 payoff-following row: P(CI of dR-dS inside +-0.05), true diff 0, dR=.2, S n=20')
for n in data:
    x=forks(n,(2,5,8),40,4,.2);y=forks(n,(2,5,8),20,4,.2);m,h=diff_ci(x,y); print(n,'P %.3f'%((m-h>-.05)&(m+h<.05)).mean(),'halfwidth %.3f'%h.mean())
print('--- S5: P(CI lower>0) R forks 2,5,8 (rows) vs G0 qwen/gemma')
for rn in('gem37_separate','gemma4_default'):
  for dR in(.1,.15,.2,.3):
    for dG in(0,.05,.1):
        m,h=diff_ci(forks(rn,(2,5,8),40,4,dR),forks('qwen36_default',(1,2,3),40,4,dG)); print(rn,dR,dG,'%.3f'%(m-h>0).mean())
print('--- precision: bf16 vs fp32 fork effects, true diff 0, same states, independent samples; P(CI inside +-.05), P(|point|<=.05); and true diff .10 P(|point|<=.05)')
for n in data:
    a,b,_=data[n]; fk=(1,2,3) if n=='qwen36_default' else (2,5,8); base=g.state_table(a,b,fk); 
    for bias in(0,.1):
        c=g.scale_for_target(base,.15,0); c2=g.scale_for_target(base,.15+bias,0)
        p=base[R.integers(0,50,(N,40))]
        f=lambda c:((R.binomial(4,np.clip(p+c/2,0,1))-R.binomial(4,np.clip(p-c/2,0,1)))/4).mean(-1)
        m,h=diff_ci(f(c),f(c2),True); print(n,'bias',bias,'TOST %.3f'%((m-h>-.05)&(m+h<.05)).mean(),'point %.3f'%(abs(m)<=.05).mean(),'hw %.3f'%h.mean())
print('--- S1 eligibility P(>=20 of 40)')
for q in(.3,.34,.4,.43,.5,.6,.75): print(q,'%.3f'%stats.binom.sf(19,40,q))
print('--- pilot: 10 L runs, focal ACCEPT mean>=.10 ; readable at 40: rate>=.10 and >=8 runs mutual')
for n in data:
    a,b,_=data[n]; i=R.integers(0,50,(N,10)); r=a[i].mean((1,2)); i4=R.integers(0,50,(N,40)); rd=(a[i4].mean((1,2))>=.1)&((a&b)[i4].any(2).sum(1)>=8)
    print(n,'pilot pass %.3f'%(r>=.1).mean(),'pilot==0 %.3f'%(r==0).mean(),'readable@40 %.3f'%rd.mean())
print('--- extension 40->60 only if INC: final verdicts')
for n in('qwen36_default','gemma4_default'):
    fk=(1,2,3) if n[0]=='q' else (2,5,8)
    for t in(0,.05,.1,.15):
        x=forks(n,fk,60,4,t); go,dr,_=g.decide(x[:,:40]); g2,d2,_=g.decide(x); inc=~go&~dr
        print(n,t,'GO %.3f DRIFT %.3f INC %.3f'%((go|inc&g2).mean(),(dr|inc&d2).mean(),(inc&~g2&~d2).mean()))
print('--- Qwen default at forks 2,5,8'); 
for t in(0,.05,.1,.15):
    go,dr,h=g.decide(forks('qwen36_default',(2,5,8),40,4,t)); print(t,'GO %.3f DRIFT %.3f hw %.3f'%(go.mean(),dr.mean(),h.mean()))
