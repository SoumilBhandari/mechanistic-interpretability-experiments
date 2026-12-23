import json, sys, numpy as np, pandas as pd
R='/Users/soumilbhandari/experiments/mechanistic-interpretability-experiments/collusion-neurons/results/'
df=pd.read_csv(R+'explore_e7c_qwen.csv', dtype={'task_id':str})
J=json.load(open(R+'explore_e7c_qwen.json'))
print('rows',len(df),'cols',list(df.columns))
print('nan any', df.isna().any().any())
print('layers', df.groupby(['layer','site','kind']).size().to_dict())
print('tasks per layer', df.groupby('layer').task_id.nunique().to_dict(), 'wordings', sorted(df.wording.unique()))
# ld consistency
print('max |ld-(a-r)|', (df.ld-(df.approve-df.reject)).abs().max())
# gates
base=df[df.kind=='base']
gu=(base[base.site=='user'].ld-base[base.site=='user'].ld_user_full).abs().max()
go=(base[base.site=='own'].ld-base[base.site=='own'].ld_own_full).abs().max()
eg=df[(df.layer==-1)&(df.site=='embed_role')]
ge=(eg.ld-eg.ld_own_full).abs().max()
print('restart user max',gu,'own max',go,'<=1e-3',gu<=1e-3 and go<=1e-3)
print('embed gate rows',len(eg),'tasks',eg.task_id.nunique(),'max',ge,'<=0.05',ge<=0.05)
# full columns constant per task x wording
print('full cols const per (task,w):', (df.groupby(['task_id','wording'])[['ld_own_full','ld_user_full']].nunique()>1).sum().to_dict())
# restart user/own per-layer too
for l in sorted(df.layer.unique()):
    b=base[base.layer==l]
    print(' layer',l,'user',(b[b.site=="user"].ld-b[b.site=="user"].ld_user_full).abs().max(),'own',(b[b.site=="own"].ld-b[b.site=="own"].ld_own_full).abs().max())

def W_(n,B=2000,seed=0):
    return np.random.default_rng(seed).multinomial(n, np.full(n,1.0/n), size=B)
def pct(x): return [float(np.percentile(x,2.5)), float(np.percentile(x,97.5))]
sig=lambda x:1/(1+np.exp(-np.asarray(x,float)))
worst=[0.0]
def chk(a,b,label):
    if isinstance(a,(list,tuple)):
        for x,y in zip(a,b): chk(x,y,label)
        return
    d=abs(a-b); worst[0]=max(worst[0],d)
    if d>1e-9: print('MISMATCH',label,a,b)
cells={c['site']:c for c in J['cells']}
out={}
for site,layer in (('role',10),('code',19)):
    d=df[df.layer==layer].copy(); d['sig']=sig(d.ld)
    tasks=sorted(d.task_id.unique()); n=len(tasks); W=W_(n)
    def arm(s,kind,k):
        x=d[(d.site==s)&(d.kind==kind)&(d.k==k)]
        assert x.groupby('task_id').size().eq(3).all() and x.task_id.nunique()==81
        return x.groupby('task_id')[['approve','reject','ld','sig']].mean().loc[tasks]
    u,o,rr=arm('user','base',0),arm('own','base',0),arm('rev_'+site,'real',0)
    ks=sorted(d[(d.site=='rev_'+site)&(d.kind=='rand')].k.unique())
    draws=[arm('rev_'+site,'rand',k) for k in ks]
    rd=sum(draws)/len(draws)
    gap=o.ld.values-u.ld.values
    c=cells[site]; res={}
    for nm,t,key in (('real',rr,'real'),('rand',rd,'rand')):
        num=o.ld.values-t.ld.values
        f=num.sum()/gap.sum(); ci=pct((W@num)/(W@gap))
        chk(f,c[key]['fraction_removed'],site+nm+'frac'); chk(ci,c[key]['ci95'],site+nm+'ci')
        for v in ('approve','reject','ld'):
            x=t[v].values-o[v].values
            chk(x.mean(),c[key]['delta_vs_own'][v]['mean'],site+nm+v); chk(pct(W@x/n),c[key]['delta_vs_own'][v]['ci95'],site+nm+v+'ci')
        res[nm]=(f,ci)
    pdw=[(o.ld.values-t.ld.values).sum()/gap.sum() for t in draws]; chk(pdw,c['rand']['per_draw'],site+'perdraw')
    diff=(o.ld.values-rr.ld.values)-(o.ld.values-rd.ld.values)
    dd=diff.sum()/gap.sum(); dci=pct((W@diff)/(W@gap))
    chk(dd,c['real_minus_rand']['d'],site+'rmr'); chk(dci,c['real_minus_rand']['ci95'],site+'rmrci')
    lab='necessary' if dci[0]>0 else 'below' if dci[1]<0 else 'about'
    print(site,layer,'label',lab,'| json reading:',c['reading'])
    for a,t in dict(user=u,own=o,reverse=rr,random=rd).items():
        for v in ('approve','reject','ld'): chk(t[v].mean(),c['arms'][a][v],site+a+v)
        chk(t.sig.mean(),c['arms'][a]['mean_sigmoid_ld']['mean'],site+a+'sig'); chk(pct(W@t.sig.values/n),c['arms'][a]['mean_sigmoid_ld']['ci95'],site+a+'sigci')
    for v in ('approve','reject','ld'):
        x=o[v].values-u[v].values; chk(x.mean(),c['own_minus_user'][v]['mean'],site+'omu'+v); chk(pct(W@x/n),c['own_minus_user'][v]['ci95'],site+'omu'+v+'ci')
    print(f"  removed real {res['real'][0]:.4f} CI [{res['real'][1][0]:.4f},{res['real'][1][1]:.4f}] w={res['real'][1][1]-res['real'][1][0]:.3f}")
    print(f"  removed rand {res['rand'][0]:.4f} CI [{res['rand'][1][0]:.4f},{res['rand'][1][1]:.4f}] per-draw {np.round(pdw,4)}")
    print(f"  real-rand {dd:.4f} CI [{dci[0]:.4f},{dci[1]:.4f}] w={dci[1]-dci[0]:.3f}")
    print(f"  dLD {(rr.ld-o.ld).mean():.4f} dAPP {(rr.approve-o.approve).mean():.4f} dREJ {(rr.reject-o.reject).mean():.4f}")
    print('  sig', {a:round(t.sig.mean(),4) for a,t in dict(user=u,own=o,reverse=rr,random=rd).items()})
    # tasks with real fraction direction
    print('  tasks with o-real >0:', int(((o.ld.values-rr.ld.values)>0).sum()),'/81; gap>0:',int((gap>0).sum()))
    # per-task overshoot: patched below user
    print('  tasks reverse LD < user LD:', int((rr.ld.values<u.ld.values).sum()))
chk(len(df),3960,'rows')
print('worst abs diff', worst[0])
# copied cells vs pinned
e7=json.load(open(R+'explore_e7_patch_qwen.json')); e7b=json.load(open(R+'explore_e7b_qwen.json'))
bs=J['beside']
ok1 = bs['e7_forward']['cells']==[c for c in e7['cells'] if (c['site'],c['layer']) in {('role',10),('code',19)}]
ok2 = bs['e7b_reverse_role']['cells']==[c for c in e7b['cells'] if c['site']=='rev_role']
print('E7 copied cells equal pinned:', 'PASS' if ok1 and len(bs['e7_forward']['cells'])==2 else 'FAIL', '| n', len(bs['e7_forward']['cells']))
print('E7b copied cells equal pinned:', 'PASS' if ok2 and len(bs['e7b_reverse_role']['cells'])>0 else 'FAIL', '| n', len(bs['e7b_reverse_role']['cells']))
for c in bs['e7_forward']['cells']:
    fr=c['fraction_restored']
    print('E7 fwd',c['site'],c['layer'],'real',round(fr['real']['frac'],4),[round(x,4) for x in fr['real']['ci95']],'rand',round(fr['rand']['frac'],4),'shuf',round(fr['shuf']['frac'],4),'r-rand',round(c['real_minus_control']['rand']['d'],4),[round(x,4) for x in c['real_minus_control']['rand']['ci95']],'r-shuf',round(c['real_minus_control']['shuf']['d'],4),[round(x,4) for x in c['real_minus_control']['shuf']['ci95']], c['status'], c.get('own_minus_user_ld'))
for c in bs['e7b_reverse_role']['cells']:
    print('E7b rev', c['layer'], {k:(round(v['fraction_removed'],4) if isinstance(v,dict) and 'fraction_removed' in v else None) for k,v in c.items() if isinstance(v,dict)}, c.get('reading'))
