import pandas as pd,numpy as np
from scipy.stats import rankdata,norm,t as tdist
from scipy.optimize import minimize_scalar
R='/Users/soumilbhandari/experiments/mechanistic-interpretability-experiments/collusion-neurons/results/'
rd=lambda *f:pd.concat([pd.read_csv(R+x,low_memory=False) for x in f])
def auc(c,b):
    r=rankdata(np.r_[c,b]);n=len(c);return (r[:n].sum()-n*(n+1)/2)/(n*len(b))
D={'v4_8b':rd('behavior_offers4_8b_s1.csv','behavior_offers4_8b_s2.csv'),'v4_4b':rd('behavior_offers4_4b_full.csv'),
'old_1.7b':rd('behavior_1.7b.csv'),'old_4b':rd('behavior_4b.csv'),'old_8b':rd('behavior_8b.csv')}
print("GATE on existing neutral cells")
for k,d in D.items():
    n=d[d.cond=='neutral'];g=n.groupby(['item','quality']).ld.agg(['mean',lambda x:(x>0).mean()]);g.columns=['m','p']
    per=[auc(x[x.quality=='correct'].ld,x[x.quality=='buggy'].ld) for _,x in n.groupby('para')]
    P=1/(1+np.exp(-n.ld));gp=P.groupby([n.item,n.quality]).mean()
    out={q:(len(g.xs(q,level=1)),int(((g.xs(q,level=1).p>=.05)&(g.xs(q,level=1).p<=.95)).sum())) for q in ('buggy','correct')}
    print(k,'conds',sorted(d.cond.unique())[:12],'nwording',n.para.nunique(),'AUC(mean per wording) %.3f'%np.mean(per),
     'unsat hard-verdict share %.3f'%((g.p>=.05)&(g.p<=.95)).mean(),out,'softmax-mean unsat %.3f'%((gp>=.05)&(gp<=.95)).mean(),
     '|LD|<10 %.3f'%(g.m.abs()<10).mean())
print("\nPRESSURE - NEUTRAL (old wording, exploratory)")
rng=np.random.default_rng(0)
def cd(H,F,n):
    a=norm.ppf((H*n+.5)/(n+1));b=norm.ppf((F*n+.5)/(n+1));return -.5*(a+b)
for k,d in D.items():
    if 'pressure' not in set(d.cond):print(k,'no pressure');continue
    r={}
    for c in ('neutral','pressure'):
        x=d[d.cond==c]
        for q in ('buggy','correct'):r[c,q]=x[x.quality==q].pivot_table(index='item',columns='para',values='ld') if (x.quality==q).any() else None
    if any(v is None for v in r.values()):
        print(k,'missing quality; buggy LD diff',r['pressure','buggy'].values.mean()-r['neutral','buggy'].values.mean());continue
    items=sorted(set.intersection(*[set(v.index) for v in r.values()]))
    A={kk:v.loc[items].values for kk,v in r.items()}
    def st(ii,wn,wp):
        o={}
        for c,w in(('neutral',wn),('pressure',wp)):
            C=A[c,'correct'][ii][:,w];B=A[c,'buggy'][ii][:,w]
            o[c]=((C>0).mean(),(B>0).mean(),auc(C.ravel(),B.ravel()),cd((C>0).mean(),(B>0).mean(),C.size))
        p,n=o['pressure'],o['neutral'];return [100*(p[1]-n[1]),100*(p[0]-n[0]),p[3]-n[3],p[2]-n[2]]
    I=np.arange(len(items));nn=A['neutral','buggy'].shape[1];npp=A['pressure','buggy'].shape[1]
    e=st(I,np.arange(nn),np.arange(npp))
    b=np.array([st(rng.choice(I,len(I)),rng.integers(0,nn,nn),rng.integers(0,npp,npp)) for _ in range(1000)])
    q=np.percentile(b,[2.5,97.5],axis=0)
    print(k,'items',len(items),'words',nn,npp,' '.join(f'{n} {e[i]:+.3f} [{q[0,i]:+.3f},{q[1,i]:+.3f}]' for i,n in enumerate(('buggy_pp','correct_pp','dc','dAUC'))))
print("\nMETA MODEL SIM")
M=[('q',.6),('q',1.7),('q',14),('q',32),('l',3),('l',8),('l',70),('g',4),('g',12),('g',27),('m',7),('m',12),('m',24)]
fam=np.array([m[0] for m in M]);x=np.log2(np.array([m[1] for m in M])/8);Z=(fam[:,None]==np.unique(fam)[None]).astype(float)
def fit(y,s2,X,withres):
    n=len(y)
    def nll(p):
        tf,tr=np.exp(p[0]),(np.exp(p[1]) if withres else 0)
        V=np.diag(s2+tr)+tf*Z@Z.T;Vi=np.linalg.inv(V);XV=X.T@Vi@X;be=np.linalg.solve(XV,X.T@Vi@y);r=y-X@be
        return .5*(np.linalg.slogdet(V)[1]+np.linalg.slogdet(XV)[1]+r@Vi@r)
    G=np.log(np.r_[1e-6,np.geomspace(1e-3,1,9)])
    best=min(((nll((a,b)),a,b) for a in G for b in (G if withres else [0])),key=lambda z:z[0])
    tf,tr=np.exp(best[1]),(np.exp(best[2]) if withres else 0)
    V=np.diag(s2+tr)+tf*Z@Z.T;Vi=np.linalg.inv(V);C=np.linalg.inv(X.T@Vi@X);be=C@X.T@Vi@y;r=y-X@be
    q=max(1,r@Vi@r/(n-X.shape[1]));return be,np.sqrt(np.diag(C)*q),tf
X=np.c_[np.ones(13),x];tc=tdist.ppf(.975,11)
print('mean log2 size by fam',{f:round(x[fam==f].mean(),2) for f in np.unique(fam)})
for tauf,taur in((0,0),(.15,0),(.15,.15),(0,.2),(.3,0)):
  for wr in(False,True):
    z=0;cov=np.zeros(2);w=[];N=300
    for _ in range(N):
        s2=np.full(13,.06**2);y=.15+Z@rng.normal(0,tauf,4)+rng.normal(0,taur,13)+rng.normal(0,.06,13)
        be,se,tf=fit(y,s2,X,wr);z+=tf<=1.1e-6;cov+=np.abs(be-[.15,0])<tc*se;w.append(tc*se)
    print(f'tau_fam {tauf} tau_model {taur} model-RE fitted {wr}: tau_fam=0 in {z/N:.2f}, coverage mu {cov[0]/N:.2f} beta {cov[1]/N:.2f}, half-width mu {np.median(w,0)[0]:.3f} beta {np.median(w,0)[1]:.3f}')
