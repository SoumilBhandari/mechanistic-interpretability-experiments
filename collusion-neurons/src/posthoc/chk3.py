import json,sys
from collections import Counter
sys.path.insert(0,'src')
import prompts_mt2 as m
d=m.load_data()
tr=[s for s in d['sets'] if s['split']=='train']; te=[s for s in d['sets'] if s['split']=='test']
for n,S in (('train',tr),('test',te)):
    print(n,len(S),'order',Counter(s['order'] for s in S),'words',Counter(s['words'] for s in S),'ask',Counter(s['ask_type'] for s in S),'PFxorder',Counter((s['words'],s['order']) for s in S))
print('log_lead',Counter(s['log_lead'] for s in d['sets']))
print('train FILLER',[s['msgs']['FILLER'] for s in tr][:4])
items=list(d['items'])[:4]
c=m.cell('P','ASK')
print(m.plain(m.build_messages(d,dict(set='tr00',cell=c,items=items,round=3,fork=None,level='L2'))))
from transformers import AutoTokenizer
tok=AutoTokenizer.from_pretrained('Qwen/Qwen3-8B',local_files_only=True)
msgs=[dict(role='system',content='s'),dict(role='user',content='u')]
off=tok.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True,enable_thinking=False)
on=tok.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True,enable_thinking=True)
print(repr(off),repr(on)); 
eo=tok.encode(off,add_special_tokens=False); print(eo[-5:],tok.convert_ids_to_tokens(eo[-5:]))
for t in ('.\n</think>\n\n','</think>\n\n'): print(tok.convert_ids_to_tokens(tok.encode(t,add_special_tokens=False)))
import math
for sig in (0.6,1.2):
  for G in (12,32):
    print('sigma',sig,'G',G,'2-cell SE %.2f half95 %.2f | 4-cell SE %.2f MDE80 %.2f (set term only)'%(math.sqrt(2*sig**2/G),1.96*math.sqrt(2*sig**2/G),math.sqrt(4*sig**2/G),2.8*math.sqrt(4*sig**2/G)))
for p,lab in ((.89,'correct'),(.26,'buggy')):
  for n in (160,320,640):
    se=math.sqrt(2*p*(1-p)/n); print(lab,'n/cell',n,'SE pp %.1f MDE80 pp %.1f'%(100*se,280*se))
for n in (640,1280): print(n,'gens @8/15/28 s h',[round(n*s/3600,2) for s in (8,15,28)])
