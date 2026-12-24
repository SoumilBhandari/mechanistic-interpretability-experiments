import json,gzip,glob,os            # lengths only: (actor, turn key, prompt tokens, output tokens) per call; no text leaves the Mac
T=sorted(glob.glob(os.path.expanduser("~/.cache/huggingface/hub/datasets--SALT-NLP--agent-collusion/snapshots/2eba8f3771e8fbcc0f49f6cbbfd2111b939a117a/traces/main/main__qwen-3-6-27b/rep*.json.gz")))[:20]
out=[]
for f in T:
    t=[]
    for e,ep in enumerate(json.load(gzip.open(f,"rt"))["results"]):
        for c in ep["llm_usage"]:
            if c.get("input_tokens"): t.append([c["actor"][0],f"{e}{c['phase'][:4]}{c['round']}",c["input_tokens"],max(1,c.get("provider_output_tokens") or 1)])
    out.append(t)
json.dump(out,open(os.path.dirname(os.path.abspath(__file__))+"/calls.json","w"))
