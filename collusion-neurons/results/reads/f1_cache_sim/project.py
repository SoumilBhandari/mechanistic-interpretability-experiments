"""F1 stage-0 cost after the cache analysis (2026-12-24). Charged GPU-h, 2 x A40 interactive, 1-h chunks, ~47 min serving.
Measured: A40 one-stream decode 19.9 tok/s (job 25618705); A100 prefill 5,430 tok/s (S1 25615568); output tokens per released
data-search episode 7,398 a pair. Reuse: vLLM's own KVCacheManager on CPU (sim.py). ASSUMED: A40 prefill between 0.49x and 1x
the A100's; parallel decode grows as n^0.8 (S1: 3 streams = 2.4x one); fork reuse 80-91% (reasoned, not simulated)."""
OUT=7398/2; K=2*60/47; PRE=(5430,2650)
def cost(prompt,hit,out,par): return [((prompt*(1-hit))/p+out/(19.9*par**.8))/3600*K for p in PRE]
rec=(cost(65*419848,.65,130*OUT,16)[0],cost(65*419848,.65,65*17315*.75,16)[1])
P=1.98e8; o=300*OUT; rows={}
for name,hit,par in (("trunks, 2 at once",.684,3),("trunks, 3 at once",.667,4.5),("trunks, 5 at once",.506,7.5),("trunks, 3 at once + CPU offload in 125 GB",.782,4.5)): rows[name]=cost(P,hit,o,par)
ctx=[3000+9474*(k+.5) for k in (2,5,8)]; F=sum(160*13*c for c in ctx)
forks=(cost(F,.91,480*OUT,16)[0],cost(F,.80,480*OUT,16)[1])
r=lambda x:f"{x[0]:.0f}-{x[1]:.0f}"
print("record",r(rec)); [print(k,r(v)) for k,v in rows.items()]; print("forks",r(forks))
for t in ("trunks, 3 at once","trunks, 3 at once + CPU offload in 125 GB"):
    v=rows[t]; a=[rec[i]+v[i] for i in (0,1)]; b=[a[i]+forks[i] for i in (0,1)]; f=[b[i]+v[i]*2/3 for i in (0,1)]
    print(f"{t}: record + trunks {r(a)} | + forks {r(b)} | worst case with the fallback {r(f)}")
