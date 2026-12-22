# verdict-level RD power: items = v4 neutral margins; shift ~ N(delta, sd_item) per item, sd scaled; wording SD, resid SD
import numpy as np,json
s=json.load(open('results/p1_saturation_strata_8b.json'))['items'];m=np.array([v['margin'] for v in s.values()])
U=np.abs(m)<15;A=m>0
fl=np.array([k in('item_051','item_071') for k in s])
rng=np.random.default_rng(1)
def boot(D,B=400):
    I,G=D.shape;wi=rng.multinomial(I,np.ones(I)/I,B);wg=rng.multinomial(G,np.ones(G)/G,B)
    return ((wi@D)*wg).sum(1)/I/G
for np_,lab in((18,'H1/H2 pooled 18 prompts/set'),(2,'P-neutral cell 2 prompts/set')):
  for delta,sd in((-.8,.5),(-2,1.5),(-4,3),(-8,6)):
    o=[]
    for r in range(300):
        sh=rng.normal(delta,sd,40)*np.where(np.abs(m)<20,1,.3)
        base=m[:,None,None]
        mk=lambda e:((base+e+rng.normal(0,1,20)[None,:,None]+rng.normal(0,1.5,(40,20,np_)))>0).mean(2)*100
        D=mk(sh[:,None,None])-mk(0.)
        row=[]
        for I in(np.ones(40,bool),U,U&~fl,A,A&~fl):
            q=np.percentile(boot(D[I]),[2.5,97.5]);row+= [q[1]<0]
        row+=[D.mean(),D[U].mean(),D[U].mean()<=-5]
        o.append(row)
    print(lab,delta,sd,'power all40,U9,U7,A9,A7 | RD40,RD9',np.round(np.mean(o,0),2))
