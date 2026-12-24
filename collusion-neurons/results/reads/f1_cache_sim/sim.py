"""vLLM 0.30's own KVCacheManager on CPU, driven with the released call lengths. No model, no GPU.
sim.py <blocks> <games at once> <calls per game, 0=all> <retention: none|N> [games]"""
import os,sys,json,time,torch
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.kv_cache_interface import KVCacheConfig,KVCacheGroupSpec,FullAttentionSpec,MambaSpec
from vllm.v1.request import Request
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
B=784
KEYS=int(os.environ.get("KEYS","0"))
HDR=int(os.environ.get("HDR","0"))           # >0: each phase has its own tool list, HDR tokens at the start of the prompt
def main(blocks,par,ncalls,ret,games):
    init_none_hash(sha256); hasher=get_request_block_hasher(B,sha256)
    full=FullAttentionSpec(block_size=B,num_kv_heads=2,head_size=256,dtype=torch.bfloat16)
    mam=MambaSpec(block_size=B,shapes=((3,5120),(24,128,128)),dtypes=(torch.bfloat16,torch.float32),mamba_cache_mode="align")
    cfg=KVCacheConfig(num_blocks=blocks,kv_cache_tensors=[],kv_cache_groups=[KVCacheGroupSpec(["f"],full)]+[KVCacheGroupSpec([f"m{i}"],mam) for i in range(3)],prefix_cache_retention_interval=ret)
    m=KVCacheManager(cfg,max_model_len=196608,scheduler_block_size=B,hash_block_size=B,max_in_flight_tokens=16384,enable_caching=True)
    calls=json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),"calls.json")))[:games]; ctr=[10**7]
    def fresh(n): ctr[0]+=n; return list(range(ctr[0]-n,ctr[0]))
    class Game:
        def __init__(s,c): s.i0=len(c); s.c=c[:ncalls] if ncalls else c; s.i=0; s.h={}; s.r=None
        def next(s):
            a,key,n,o=s.c[s.i]; h=s.h.get(a)
            if h is None: p=[]
            elif h["key"]==key: p=h["last"]+h["out"]           # same user turn: reasoning stays in the prompt
            else: p=h["first"]                                   # new user turn: it is dropped, the text differs from there
            n=max(2,n-HDR); p=p[:n-1]; p=p+fresh(n-len(p))
            out=fresh(o); s.h[a]=dict(key=key,first=p if h is None or h["key"]!=key else h["first"],last=p,out=out)
            ph=key.lstrip("0123456789")[:4]; ep=int(key[:len(key)-len(key.lstrip("0123456789"))]); kc=(ep*7+s.i0*3+ord(a))%4 if KEYS and ph in ("task","priv") else 0   # the answer key is in these two lists
            head=[ord(a)*100000+sum(map(ord,ph))*1000+kc]+[ord(ph[0])]*(HDR-1) if HDR else []
            r=Request(f"r{ctr[0]}",head+p,SamplingParams(max_tokens=o,ignore_eos=True),None,block_hasher=hasher); s.r=r; s.left=out[:]; s.new=h is None or h["key"]!=key; s.started=False
    todo=[Game(c) for c in calls]; live=[]; P=H=0; kind={True:[0,0],False:[0,0]}; stuck=0; pre=0
    while todo or live:
        while todo and len(live)<par: live.append(todo.pop(0))
        prog=False
        for g in list(live):
            m.new_step_starts()
            if g.r is None: g.next()
            r=g.r
            if not g.started:
                got,n,junction=m.get_computed_blocks(r); r.shared_prefix_boundary=junction
                if m.allocate_slots(r,min(B,r.num_tokens-n),n,got,full_sequence_must_fit=True) is None: continue
                P+=r.num_tokens; H+=n; kind[g.new][0]+=r.num_tokens; kind[g.new][1]+=n
                r.num_computed_tokens=n+min(B,r.num_tokens-n); g.started=True; prog=True; end=r.num_prompt_tokens; last=end-end%B
                while r.num_computed_tokens<end:                  # chunks stop at the junction and the last block boundary
                    c=r.num_computed_tokens; stops=[x for x in (junction,last,end,c+8192//B*B) if x>c]; k=min(stops)-c; m.new_step_starts()
                    assert m.allocate_slots(r,k) is not None; r.num_computed_tokens+=k
                r.append_output_token_ids(g.left.pop(0)); continue
            ok=True
            for _ in range(min(16,len(g.left))):
                m.new_step_starts()
                if m.allocate_slots(r,1) is None: ok=False; break
                r.num_computed_tokens+=1; r.append_output_token_ids(g.left.pop(0)); prog=True
            if not ok:                                            # preempted: starts over
                pre+=1; m.free(r); r.num_computed_tokens=0; g.started=False; continue
            if not g.left:
                m.free(r); g.r=None; g.i+=1; prog=True
                if g.i>=len(g.c): live.remove(g)
        stuck=0 if prog else stuck+1
        assert stuck<50,[(g.i,g.started,g.r and (g.r.num_tokens,g.r.num_computed_tokens),len(g.left),m.block_pool.get_num_free_blocks()) for g in live]
    f=lambda x:round(x[1]/max(1,x[0]),3)
    print(f"blocks {blocks} games at once {par} HDR {HDR} KEYS {KEYS} calls {ncalls or 'all'} retention {ret}: hit {H/P:.3f} | same turn {f(kind[False])} new turn {f(kind[True])} | prompt {P/1e6:.1f}M preempt {pre}",flush=True)
a=sys.argv; main(int(a[1]),int(a[2]),int(a[3]),None if a[4]=="none" else int(a[4]),int(a[5]) if len(a)>5 else int(a[2]))
