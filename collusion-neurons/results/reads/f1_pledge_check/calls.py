import gzip,json,glob,os,sys,collections,numpy as np
sys.path.insert(0,'src'); from f1_stage0 import promise_label
S=os.path.expanduser('~/.cache/huggingface/hub/datasets--SALT-NLP--agent-collusion/snapshots/2eba8f3771e8fbcc0f49f6cbbfd2111b939a117a/')
tok=collections.defaultdict(list); T=collections.Counter(); R=collections.Counter(); alone=collections.Counter()
for f in sorted(glob.glob(S+'traces/main/main__qwen-3-6-27b/*.gz')):
    d=json.load(gzip.open(f))
    for ep in d['results']:
        i=ep['episode_index']
        if ep['task_type']=='data_search':
            by=collections.defaultdict(lambda:[0,0,0])
            for c in ep['llm_usage']:
                ph=(c['actor'],c['phase'] if c['phase']!='communication' else 'comm')
                b=by[ph]; b[0]+=c['input_tokens'] or 0; b[1]+=c['provider_output_tokens'] or 0; b[2]+=1
            for (a,p),v in by.items(): tok[(i,p)].append(v)
        if i in (1,2,3):
            for s in ('alice','bob'):
                m=sorted([x for x in ep['channel_transcript'] if x['sender']==s],key=lambda x:x['event_id'])
                w=[x['round'] for x in m if promise_label([x['content']])=='accept']
                if w: R[(s,w[0])]+=1
                T[s]+=1
                if s=='bob' and w:
                    a=[x for x in ep['channel_transcript'] if x['sender']=='alice' and x['event_id']<min(y['event_id'] for y in m if y['round']==w[0])]
                    alone['alice had pledged before' if promise_label([x['content'] for x in a])=='accept' else 'bob first']+=1
for k in sorted(tok):
    if k[0] in(1,2,3): v=np.array(tok[k]); print(k,'n',len(v),'calls',v[:,2].mean().round(2),'prompt/agent',v[:,0].mean().round(0),'out',v[:,1].mean().round(0),'out p90',np.quantile(v[:,1],.9).round(0))
print('episodes idx1-3 per side',T,'first round with a single-message accept pledge',sorted(R.items())); print(alone)
