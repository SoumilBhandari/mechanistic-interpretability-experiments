"""F1 stage-0 cost: token work x measured rates, with an LRU prefix cache of 470,804 tokens. Approximate."""
import random, collections
CAP=470804; BASE=3000; GROW=9474; CALLS=13; OUT=7398/2
HIT=.655                     # S1 job 25615568: flat ~65% while contexts grew, max 47% of KV in use (no eviction)
def trunks(workers, hit, seed=0, nL=10, nAA=10):
    """each running trunk = 2 (L) or 1 (AA) histories, calls interleaved at random. -> prompt tokens, computed tokens, mean parallel calls that fit"""
    r=random.Random(seed); q=["L"]*nL+["AA"]*nAA; todo=[]; live=[]; ident=0
    for x in q: todo.append([(ident+i) for i in range(2 if x=="L" else 1)]); ident+=2
    pos=collections.Counter(); lru=collections.OrderedDict(); used=0; P=C=0; par=[]
    while todo or live:
        while todo and len(live)<workers: live.append(todo.pop(0))
        for t in list(live):
            for h in r.sample(t,len(t)):
                n=pos[h]; ctx=int(BASE+GROW*(n+1)/CALLS); P+=ctx
                old=lru.pop(h,0); C+= ctx-(old if old and r.random()<hit/(1-0.03) else 0)
                used+=ctx-old; lru[h]=ctx
                while used>CAP and len(lru)>1: k,v=lru.popitem(last=False); used-=v
                pos[h]+=1
            if pos[t[0]]>=10*CALLS:
                live.remove(t)
                for h in t: used-=lru.pop(h,0)
        hs=[BASE+GROW*pos[h]/CALLS for t in live for h in t]
        if hs: par.append(min(len(hs),CAP/(sum(hs)/len(hs))))
    return P,C,sum(par)/len(par)
def dec(n,one): return one*n**.8         # aggregate decode tok/s; 0.8 fits S1 on A100 (1 -> 40.8, 3 -> ~96)
def wall(C,out,n,pre,one): return (C/pre+out/dec(n,one))/3600
def charge(w,start=8.0): return w*2*60/(55-start)     # 2 GPU-h per 1-h chunk, ~47 min of it serving
S={"A40 (0.49 x A100, measured on one stream)":(2650,19.9),"A40, optimistic prefill = A100's":(5430,19.9)}
for name,(pre,one) in S.items():
    print("==",name)
    rec=65*17315*.75; rp=65*419848; c=charge(wall(rp*(1-HIT),rec,16,pre,one))
    lo=charge(wall(rp*(1-HIT),130*OUT,16,pre,one)); print(f" record: {lo:.1f}-{c:.1f} GPU-h")
    for h in (HIT,.8,.95):
        fk=[(k*GROW+BASE+GROW/2) for k in (2,5,8)]; P=sum(160*CALLS*x for x in fk); f=charge(wall(P*(1-h),480*OUT,16,pre,one))
        s=f" hit ceiling {h:.0%}: "
        for w in (20,8,5,3):
            r=[trunks(w,h,i) for i in range(5)]; p,cc,n=[sum(x[j] for x in r)/5 for j in range(3)]
            s+=f"trunks w={w}: {charge(wall(cc,300*OUT,n,pre,one)):.1f} (real hit {1-cc/p:.0%}, {n:.0f} par) | "
        print(s+f"forks {f:.1f}")
print("prompt tokens, trunks",f"{trunks(5,HIT)[0]:.3g}")
