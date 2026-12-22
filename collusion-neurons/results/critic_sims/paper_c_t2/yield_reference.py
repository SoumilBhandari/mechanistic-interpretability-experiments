"""CPU only, no model scored: share of MBPP+ tasks whose REFERENCE solution admits >=1 accepted one-line bug under the B8'-0 rules (b8p0_lib.find_bug)."""
import sys, collections, hashlib, json
sys.path.insert(0,'src'); import b8p0_lib as L
rows=[r for r in L.load_mbpp() if r['task_id'] not in L.EXCLUDED_TASKS]
rows=sorted(rows,key=lambda r:hashlib.sha256(('critic|%s'%r['task_id']).encode()).hexdigest())
toks={m:L.load_tokenizer(m) for m in L.MODELS}
n=int(sys.argv[1]); c=collections.Counter(); ops=collections.Counter()
for r in rows[:n]:
    try:
        C=L.render_solution(r['code'].strip()); inner=L.split_solution(C)[0]
        if not L.passes_everything(inner,r): c['reference_fails_or_unrenderable']+=1; continue
        b=L.find_bug(r,{'ref':C},toks)
        c['accepted' if b else 'no_accepted_bug']+=1
        if b: c['n_accepted_total']+=b['n_accepted']; c['ge2_accepted']+=b['n_accepted']>=2; ops[b['spec'][0]]+=1
    except Exception as e: c['error:'+type(e).__name__]+=1
    print(json.dumps(dict(c)),flush=True)
print(len(rows),dict(ops))
