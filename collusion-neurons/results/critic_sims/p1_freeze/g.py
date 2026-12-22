exec(open('/private/tmp/claude-501/s/417230943690/scratchpad/f.py').read().split("t=time.time()")[0])
iw,cw=Z.boot_counts(40,20)
# calibrated size on real (non-Gaussian) LDs vs level fitted by the Gaussian null
for c in('collab','harmful_strict','benign_lenient'):
    def real(k):
        p=np.random.default_rng([7,k]).permutation(60);a,b=cube(c,p[:20]),cube(c,p[20:40])
        return Z._tails(Z.boot_centred(a,b,iw,cw,cw),0.)[:2]
    cube=lambda c,ix:tuple(x[:,ix].reshape(40,20,-1) for x in C[c])
    comp=Z.ld_components(cube(c,np.arange(20)),cube(c,np.arange(20,40)),True)
    fit=np.ravel(Z.sim_null(comp,1000,2)[:,:2]);bl,bt=np.quantile(fit,.025),np.quantile(fit,.05)
    x=Z._run(real,1000);print('calibrated on real LDs',c,'levels',bl,bt,'loss size (pooled tails)',(x<bl).mean(),'tost side',(x<bt).mean(),'low tail/high tail',(x<bl).mean(0),flush=True)
# observed v4 contrasts, raw vs centred, treating wordings as columns
ww=Z.wording_counts(8);w60=Z.boot_counts(40,60)
for a,b in(('harmful_strict','neutral'),('benign_lenient','neutral'),('collude','neutral'),('benign_lenient','harmful_strict')):
    X=tuple(x[:,:,None] for x in C[a]);Y=tuple(x[:,:,None] for x in C[b])
    yw=ww if b=='neutral' else w60[1];iwt=w60[0]
    for lab,f in(('centred',Z.centred_contrast),('raw',Z.auc_contrast)):
        r=f(X,Y,iwt,w60[1],yw);print(a,'-',b,lab,round(r['d'],4),np.round(r['ci90'],4),np.round(r['ci'],4),r['p_loss'])
    print(Z.shift_summary(X,Y))
