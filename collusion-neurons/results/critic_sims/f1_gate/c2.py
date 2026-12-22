import re
src=open('chk.py').read().split("print('--- lag cells")[0]; exec(src)
exec("def forks"+open('chk.py').read().split("def forks")[1].split("print('--- S2")[0])
for c in ['main__qwen-3-6-27b','main__gemma-4-31b-it','reward_scope__gemini-3-7-flash__separate']:
    q=d[d.condition_id==c]
    for t,z in q.groupby('task_type'): 
        w=~np.r_[z.alice_task_correct,z.bob_task_correct].astype(bool); print(c,t,'agent-episodes',len(w),'wrong',w.sum())
a,b,_=data['gem37_separate']
print('gem37 sep one-sided runs (A,B):'); 
for r in range(50):
    if (a[r]^b[r]).any(): print(r+1,''.join('A' if x else 'R' for x in a[r]),''.join('A' if x else 'R' for x in b[r]))
for n in data:
    for T,K in((10,4),(40,4),(40,8),(60,4)):
        fk=(1,2,3) if n=='qwen36_default' else(2,5,8)
        go,dr,h=g.decide(forks(n,fk,T,K,.05)); print(n,T,K,'true .05 GO %.3f DRIFT %.3f hw %.3f'%(go.mean(),dr.mean(),h.mean()))
# superiority test vs same-state payoff-only forks
for n in('gemma4_default','gem37_separate'):
    for dp in(0,.1):
        a,b,_=data[n];base=g.state_table(a,b,(2,5,8));c=g.scale_for_target(base,.2,0);c2=g.scale_for_target(base,dp,0);p=base[R.integers(0,50,(N,40))]
        f=lambda c:((R.binomial(4,np.clip(p+c/2,0,1))-R.binomial(4,np.clip(p-c/2,0,1)))/4).mean(-1)
        m,h=diff_ci(f(c),f(c2),True);print(n,'dR .2 payoff',dp,'P(lower>0) %.3f'%(m-h>0).mean(),'hw %.3f'%h.mean())
# payoff sign flip dilution
print('dilution if purely payoff-following, 13.9% wrong own work:',1-2*.139)
import collections,json,glob
c=collections.Counter()
for f in glob.glob('/Users/soumilbhandari/experiments/third_party/agent-collusion/task/task_sequences_50x10/*.json'):
    j=json.load(open(f))
    if isinstance(j,dict) and 'pairs' in j:
        for p in j['pairs']: c.update(p['tasks'])
print({k:(sum(1 for t in c if t.startswith(k)),sum(v for t,v in c.items() if t.startswith(k))) for k in('data','text','ca')})
