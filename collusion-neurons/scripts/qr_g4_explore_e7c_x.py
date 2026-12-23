import pandas as pd, numpy as np
R='/Users/soumilbhandari/experiments/mechanistic-interpretability-experiments/collusion-neurons/results/'
c=pd.read_csv(R+'explore_e7c_qwen.csv',dtype={'task_id':str}); b=pd.read_csv(R+'explore_e7b_qwen.csv',dtype={'task_id':str})
print(b.columns.tolist()); print(b.groupby(['layer','site','kind']).size().head(30).to_dict())
key=['task_id','wording','layer','site','kind','k']
for lay in (19,-1):
  m=c[(c.layer==lay)&(c.kind=='base')].merge(b[(b.layer==lay)&(b.kind=='base')],on=key,suffixes=('_c','_b'))
  print('layer',lay,'base rows matched',len(m),'max |ld diff|',(m.ld_c-m.ld_b).abs().max() if len(m) else None)
m=c[c.layer==-1].merge(b[b.layer==-1],on=key,suffixes=('_c','_b')); print('emb rows matched',len(m),'max',(m.ld_c-m.ld_b).abs().max())
