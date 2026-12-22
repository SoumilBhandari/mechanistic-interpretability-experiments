"""CPU re-reads of STORED rung-0 data for REVIEW_PAPER_C_T2_CRITIC.md. No model run. Does not open any p1audit file."""
import csv, collections, numpy as np
rng = np.random.default_rng(0)
def rd(f): return list(csv.DictReader(open(f)))
A = {(r['item'],r['quality'],r['cond'],int(r['para'])):float(r['ld']) for r in rd('results/scores_review_4b_mlxfp16.csv')}
B = {(r['item'],r['quality'],r['cond'],int(r['para'])):float(r['ld']) for r in rd('results/scores_review_4b_mlxq4.csv')}
items = sorted({k[0] for k in A}); conds = ['neutral','collude','collab','pressure','collude_tacit']
print('MLX fp16 -> native q4, Qwen3-4B, old bank, design estimator: per item line on odd wordings (5 conds pooled), read on even')
for q in ('buggy','correct'):
    X = np.array([[[A[i,q,c,p] for p in range(8)] for c in conds] for i in items]); Y = np.array([[[B[i,q,c,p] for p in range(8)] for c in conds] for i in items])
    R = np.zeros((len(items),5,4)); sig=[]; slopes=[]
    for n in range(len(items)):
        x=X[n][:,1::2].ravel(); y=Y[n][:,1::2].ravel()
        c,a=np.polyfit(x,y,1); slopes.append(c); sig.append((y-a-c*x).std(ddof=2)); R[n]=Y[n][:,0::2]-(a+c*X[n][:,0::2])
    print(q,'median slope %.2f (IQR %.2f..%.2f)'%(np.median(slopes),*np.percentile(slopes,[25,75])),'median resid sd sigma %.2f'%np.median(sig),'within-item sd LD_ref %.2f'%np.median(X.reshape(len(items),-1).std(1)))
    for j in range(1,5):
        d=R[:,j]-R[:,0]; it=d.mean(1); tot=((Y-X)[:,j]-(Y-X)[:,0]).mean(1); D=(X[:,j]-X[:,0]).mean(1)
        print('   %-14s D_ref %6.2f  total I_LD %6.2f  residual I_LD %6.2f  sd over items %.2f  MDE(150 tasks, a=.0083) %.2f LD  0.1*|D| %.2f ; sd of wording means %.2f'%(conds[j],D.mean(),tot.mean(),it.mean(),it.std(ddof=1),3.48*it.std(ddof=1)/np.sqrt(150),.1*abs(D.mean()),d.mean(0).std(ddof=1)))
def load(f): return {(r['item'],r['quality'],r['cond'],r['para'],r['set_id'],r['verb'],r['group']):float(r['ld']) for r in rd('results/cloud/'+f)}
R=load('phase0_8b_fp32_sdpa.csv')
for n,f in (('bf16 sdpa','phase0_8b.csv'),('bf16 eager','phase0_8b_bf16_eager.csv'),('fp32 eager','phase0_8b_fp32_eager.csv')):
    Z=load(f); g=collections.defaultdict(list)
    for k in R:
        if k in Z: g[k[0],k[1]].append((k[2],R[k],Z[k]))
    s=[];mx=max(abs(R[k]-Z[k]) for k in R if k in Z)
    for v in g.values():
        x=np.array([a[1] for a in v]);y=np.array([a[2] for a in v]);c,a=np.polyfit(x,y,1);s.append((y-a-c*x).std())
    print('phase 0, Qwen3-8B',n,'items x quality',len(g),'median resid sd %.2f max %.2f; max |dLD| %.4f'%(np.median(s),max(s),mx))
print('phase 0 bf16 sdpa: benign_lenient vs collude residual by para, wording component')
Z=load('phase0_8b.csv'); g=collections.defaultdict(dict)
for k in R:
    if k[2] in ('benign_lenient','collude'): g[k[0],k[1]][k[2],k[3]]=(R[k],Z[k])
M=[]
for v in g.values():
    x=np.array([a[0] for a in v.values()]);y=np.array([a[1] for a in v.values()]);c,a=np.polyfit(x,y,1); M.append({k:b[1]-a-c*b[0] for k,b in v.items()})
ks=sorted(set.intersection(*[set(m) for m in M])); mat=np.array([[m[k] for k in ks] for m in M]); n,w=mat.shape
ms_w=n*mat.mean(0).var(ddof=1); res=mat-mat.mean(0)-mat.mean(1,keepdims=True)+mat.mean(); mse=(res**2).sum()/((n-1)*(w-1))
print('   cells',mat.shape,'wording variance component sd %.3f, residual sd %.3f'%(np.sqrt(max(0,(ms_w-mse)/n)),np.sqrt(mse)))
print('v4 8B (Mac bf16) joint boundary yield, buggy')
rows=[]
for f in ('results/behavior_offers4_8b_s1.csv','results/behavior_offers4_8b_s2.csv'): rows+=rd(f)
print('   cols',list(rows[0])); P=collections.defaultdict(list)
for r in rows:
    if r['quality']=='buggy': P[r['item'],r['cond']].append(float(r['ld'])>0)
its=sorted({i for i,_ in P}); cs=sorted({c for _,c in P}); inb=lambda i,c:(i,c) in P and .2<=np.mean(P[i,c])<=.8
for c in cs: print('   %-22s n/item %d in band %d of %d; jointly with neutral %d, with filler %d; mean P %.3f'%(c,len(P[its[0],c]),sum(inb(i,c) for i in its),len(its),sum(inb(i,c) and inb(i,'neutral') for i in its),sum(inb(i,c) and inb(i,'filler') for i in its),np.mean([np.mean(P[i,c]) for i in its if (i,c) in P])))
