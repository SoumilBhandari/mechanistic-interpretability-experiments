import pandas as pd,numpy as np
d=pd.read_csv('results/behavior_i12_stage0_8b.csv')
print(d.groupby(['kind','cell']).size())
f=d[(d.kind=='verdict')&(d.cell=='F')]
g=f.groupby(['family','level']).agg(p=('approve_cc','mean'),m=('ld_cc','mean'),s=('ld_cc','std'),n=('ld_cc','size')).reset_index()
g['b']=g.p.between(.2,.8)
print(g.groupby('level').agg(p=('p','mean'),b=('b','sum'),n=('b','size'),m=('m','mean'),sdm=('m','std'),wsd=('s','median'),lt2=('m',lambda x:(x.abs()<2).sum()),lt5=('m',lambda x:(x.abs()<5).sum())))
bug=g[g.level>0]; print('buggy unit boundary',bug.b.sum(),len(bug),'families with >=1',bug.groupby('family').b.any().sum(),bug.family.nunique())
print(bug[bug.b])
print('wording SD quantiles near |m|<10',g[g.m.abs()<10].s.describe())
# best of k specs
w=bug.pivot(index='family',columns='level',values='b')
for lv in ([1],[1,2],[1,2,3],[1,2,3,4]): print(lv,w[lv].any(axis=1).mean())
q=bug.pivot(index='family',columns='level',values='m'); print('SD of within-family LD diff L1-L2',(q[1]-q[2]).std(),'corr',q.corr().round(2).values.tolist())
sh=bug.pivot(index='family',columns='level',values='p')
a,b=sh[1],sh[2]; k=((a+b)/2).between(.2,.8); print('L1/L2 pair-mean boundary',k.sum(),'of',len(k)); print(pd.DataFrame({'a':a[k],'b':b[k]}).values.tolist(),'SD diff',(a-b)[k].std())
for name,p in [('offers8b_s1','results/behavior_offers4_8b_s1.csv')]:
    x=pd.read_csv(p); print(x.columns.tolist(), len(x)); 
p=pd.read_csv('results/cloud/phase0_8b_fp32_eager.csv'); print(p.groupby(['cond','quality']).agg(n=('ld','size'),i=('item','nunique'),pp=('approve','mean')))
n=p.groupby(['item','quality']).agg(p=('approve','mean'),m=('ld','mean'),s=('ld','std'),n=('ld','size')); print(n[n.p.between(.01,.99)])
