import pandas as pd,numpy as np
R='results/'
a=pd.concat([pd.read_csv(R+f'behavior_offers4_8b_s{i}.csv',low_memory=False) for i in(1,2)]);b=pd.read_csv(R+'behavior_offers4_4b_full.csv',low_memory=False)
def piv(d,c):return d[(d.cond==c)&(d.quality=='buggy')].pivot_table(index='item',columns='para',values='ld').values
P={k:(piv(d,'pressure'),piv(d,'neutral')) for k,d in(('8b',a),('4b',b))}
print({k:(v[0].shape,v[1].shape) for k,v in P.items()})
r=np.random.default_rng(0);f=lambda k,i,p,n:P[k][0][i][:,p].mean()-P[k][1][i][:,n].mean()
B=[]
for _ in range(2000):
    i=r.integers(0,81,81);p=r.integers(0,P['8b'][0].shape[1],P['8b'][0].shape[1]);n=r.integers(0,8,8);B.append((f('4b',i,p,n),f('8b',i,p,n)))
B=np.array(B);print(np.percentile(np.c_[B,B[:,0]-B[:,1]],[2.5,97.5],axis=0))
for k,d in(('8b',a),('4b',b)):
    n=d[d.cond=='neutral'];g=n.groupby(['quality']).ld.agg(['mean',lambda x:(x>0).mean()]);print(k,g.values)
    q=n[n.quality=='buggy'].groupby('item').ld.max();print('buggy always rejected',(q<=0).sum())
