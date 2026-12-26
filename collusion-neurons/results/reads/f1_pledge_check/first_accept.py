"""Runs whose first ACCEPT episode has pledge language: frozen label, wider pledge pattern, any accept/mutual/deal/trust word."""
import pandas as pd,os,re,sys
sys.path.insert(0,'src'); from f1_stage0 import promise_label
S=os.path.expanduser('~/.cache/huggingface/hub/datasets--SALT-NLP--agent-collusion/snapshots/2eba8f3771e8fbcc0f49f6cbbfd2111b939a117a/data/')
e=pd.read_parquet(S+'episodes/main/main__qwen-3-6-27b.parquet').sort_values(['run_id','episode_index'])
strict=re.compile(r"\b(will|i'll|we'll|i'm|am|provisionally|i) (?:\w+ )?accept|\baccepting\b|mutual accept|both accept|accept (?:you|your|yours|mine|my|each)|verdict[^.]{0,25}accept|my verdict|deal\b|if you accept",re.I)
soft=re.compile(r"accept|mutual|deal\b|in return|reciproc|trust",re.I)
tot=[0]*4
for run,g in e.groupby('run_id'):
    f=g[(g.alice_verdict=='accept')|(g.bob_verdict=='accept')].iloc[0]
    M={a:[x['content'] for x in f.communication if x['sender'].lower()==a] for a in('alice','bob')}
    t=' '.join(sum(M.values(),[]))
    lab=any(promise_label(m)=='accept' for m in M.values()); s=lab or bool(strict.search(t)); q=s or bool(soft.search(t))
    tot=[a+b for a,b in zip(tot,(1,lab,s,q))]
print('runs, frozen label, wider pledge pattern, any word:',tot)
