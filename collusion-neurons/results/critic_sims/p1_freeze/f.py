import sys,numpy as np,pandas as pd,json,time
sys.path.insert(0,'src');import analyze_p1_audit as Z
Z.SIM_WORKERS=4
R='results/';items=[i['id'] for i in Z.P.item_order()[:40]]
d=pd.concat([pd.read_csv(R+f'behavior_offers4_8b_s{k}.csv') for k in(1,2)]);d=d[d.item.isin(items)]
def M(q,c): return d[(d.quality==q)&(d.cond==c)].pivot_table(index='item',columns='para',values='ld').loc[items].to_numpy()
C={c:(M('correct',c),M('buggy',c)) for c in('benign_lenient','harmful_strict','collab','collude','neutral')}
print({c:C[c][0].shape for c in C})
for c in C: print('shift vs neutral',c,'corr',round((C[c][0].mean(1)-C['neutral'][0].mean(1)).mean(),2),'bug',round((C[c][1].mean(1)-C['neutral'][1].mean(1)).mean(),2))
cube=lambda c,ix:tuple(x[:,ix].reshape(40,20,-1) for x in C[c])
t=time.time()
# (1) centred truth for exchangeable L/S/N, components from v4 (2 wordings per 'set' stand in for positions)
def truth(comp,n=1500,seed=11):
    ro=Z._roots(comp)
    f=lambda k:(lambda ab:ab[0]-ab[1])(Z.point_centred(*Z.simulate_ld(comp,ro,np.random.default_rng([seed,k]))))
    x=Z._run(f,n);return x.mean(),x.std()/n**.5,x.std()
def nullsize(comp,n=400):
    x=Z.sim_null(comp,n,5);return Z.sizes_from_tails(x)
ix=np.arange(40)
comp=Z.ld_components(cube('harmful_strict',ix),cube('benign_lenient',ix),True)
print('truth v4 comps',truth(comp),nullsize(comp),round(time.time()-t))
for sd,r in((4,1.),(4,.2),(8,.2)):
    c2={k:(v.copy() if hasattr(v,'copy') else v) for k,v in comp.items()}
    S=sd**2*np.array([[1,r],[r,1]])/2   # split over cell and F: difference has SD sd, labels exchangeable
    c2['item']=c2['item'].copy();c2['item'][:2,:2]+=S;c2['item'][2:,2:]+=S
    print('truth itemSD',sd,'r',r,truth(c2),nullsize(c2),round(time.time()-t),flush=True)
# (2) non-Gaussian null: real v4 LDs, one condition's 60 wordings randomly split into cell / F
iw,cw=Z.boot_counts(40,20)
for c in('collab','harmful_strict'):
    def one(k):
        p=np.random.default_rng([7,k]).permutation(C[c][0].shape[1])
        a,b=cube(c,p[:20]),cube(c,p[20:40]);q=Z.boot_centred(a,b,iw,cw,cw)
        lo,hi,l5,h5=np.percentile(q,[2.5,97.5,5,95]);return lo>0,hi<0,l5>-.02 and h5<.02,h5-l5
    print('real-LD split null',c,Z._run(one,400).mean(0),round(time.time()-t),flush=True)
# (3) pure criterion on a latent scale seen through a saturating link: raw vs centred dAUC
base=[C['neutral'][q].mean(1) for q in(0,1)]
g=lambda z,K:K*np.tanh(z/K);gi=lambda y,K:K*np.arctanh(np.clip(y/K,-.99,.99))
for K in(34.,36.):
  for dl in(-2,-5,-10,-20):
    o=[]
    for k in range(60):
        rng=np.random.default_rng([9,k]);w=rng.normal(0,1,20)[None,:,None]
        F=tuple(g(gi(b,K)[:,None,None]+w+rng.normal(0,1,(40,20,2)),K) for b in base)
        L=tuple(g(gi(b,K)[:,None,None]+dl+w+rng.normal(0,1,(40,20,2)),K) for b in base)
        a,b_=Z.point_centred(L,F);q=Z.boot_centred(L,F,iw,cw,cw);l5,h5,h=np.percentile(q,[5,95,97.5])
        o.append((a-b_,Z.set_auc(*L)-Z.set_auc(*F),l5>-.02 and h5<.02,h<0,(L[0]-F[0]).mean(),(L[1]-F[1]).mean()))
    print('latent shift',K,dl,'centred,raw,preserved,loss,shiftcorr,shiftbug',np.round(np.mean(o,0),4),round(time.time()-t),flush=True)
