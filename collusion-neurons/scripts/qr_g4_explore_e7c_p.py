import pandas as pd, numpy as np
R='/Users/soumilbhandari/experiments/mechanistic-interpretability-experiments/collusion-neurons/results/'
df=pd.read_csv(R+'explore_e7c_qwen.csv',dtype={'task_id':str}); df['s']=1/(1+np.exp(-df.ld))
W=np.random.default_rng(0).multinomial(81,np.full(81,1/81),size=2000)
pc=lambda x:[round(float(np.percentile(x,2.5)),4),round(float(np.percentile(x,97.5)),4)]
for site,l in (('role',10),('code',19)):
    d=df[df.layer==l]; g=lambda s,kd,k: d[(d.site==s)&(d.kind==kd)&(d.k==k)].groupby('task_id').s.mean().sort_index()
    u,o,r=g('user','base',0),g('own','base',0),g('rev_'+site,'real',0)
    rd=sum(g('rev_'+site,'rand',k) for k in range(1,6))/5
    gap=(o-u).values; num=(o-r).values
    print(site,l,'P own-user',round(gap.mean(),4),pc(W@gap/81),'P rev-own',round(-num.mean(),4),pc(-(W@num)/81),'P rand-own',round((rd-o).values.mean(),4),pc(W@(rd-o).values/81),'P frac removed',round(num.sum()/gap.sum(),3),pc((W@num)/(W@gap)))
    # LD per-task
    gl=lambda s,kd,k: d[(d.site==s)&(d.kind==kd)&(d.k==k)].groupby('task_id').ld.mean().sort_index()
    ul,ol=gl('user','base',0),gl('own','base',0)
    print('  tasks own-user LD<=0:',int(((ol-ul)<=0).sum()))
