"""Grouped binomial logit with seed x generation x operator fixed effects.
Cluster sandwich inference at the seed level, G/(G-1) correction and t(G-1).
"""
from pathlib import Path
from collections import defaultdict
import csv, math
import numpy as np

base = Path(__file__).resolve().parents[2]/'output/ablation/full/r10_e20/shared_20/analysis_0'
names = ['deleterious','advantageous','neutral']
groups = defaultdict(list)
with (base/'individuals.csv').open() as f:
    reader = csv.reader(f)
    next(reader)
    for task,seed,g,team,parent,op,x,n,*outcomes in reader:
        if g=='0' or n=='0': continue
        n=int(n)
        y=[round(n*float(a)) for a in outcomes[:3]]
        assert sum(y)==n and all(abs(n*float(a)-b)<1e-7 for a,b in zip(outcomes,y))
        groups[task,seed,g,op].append((float(x)*10,n,*y))

def fit(task,j):
    blocks=[]
    for (t,s,g,o),rows in groups.items():
        if task!=t: continue
        v=np.asarray(rows)
        if np.ptp(v[:,0])==0 or v[:,2+j].sum() in (0,v[:,1].sum()): continue
        blocks.append((int(s),v))
    x,n,*ys=np.concatenate([v for s,v in blocks]).T
    y=ys[j]
    idx=np.repeat(np.arange(len(blocks)),[len(v) for s,v in blocks])
    seeds=np.array([s for s,v in blocks])
    def total(z): return np.bincount(idx,weights=z)
    x=x-(total(n*x)/total(n))[idx]
    a=np.log(total(y)/total(n-y))
    b=0.
    for _ in range(40):
        mu=1/(1+np.exp(-a[idx]-b*x))
        w=n*mu*(1-mu)
        residual=y-n*mu
        # Project the slope score off the nuisance intercepts.
        mx=total(w*x)/total(w)
        z=x-mx[idx]
        info=(w*z*z).sum()
        scores=total(z*residual)
        db=scores.sum()/info
        da=total(residual)/total(w)-mx*db
        if max(abs(db),max(abs(da)))<1e-10: break
        a+=da
        b+=db
    else: raise RuntimeError('fit did not converge')
    assert max(abs(total(residual)))<1e-5
    cluster=np.bincount(seeds,weights=scores)
    G=len(set(seeds))
    assert G==20
    se=math.sqrt(G/(G-1)*sum(cluster**2))/info
    # Two-sided Student t tail via the angular integral.
    def integral(a):
        vals=[a,math.sin(a)]
        for k in range(2,G-1):
            vals.append((math.sin(a)*math.cos(a)**(k-1)+(k-1)*vals[-2])/k)
        return vals[-1]
    p=1-integral(math.atan(abs(b/se)/math.sqrt(G-1)))/integral(math.pi/2)
    c=2.0930240544
    return (p,names[j],math.exp(b),math.exp(b-c*se),math.exp(b+c*se),b,se,G,len(blocks),int(n.sum()))

with (base/'binomial_tests.csv').open('w') as f:
    writer=csv.writer(f)
    writer.writerow(['task','outcome','OR_per_10pp','lower95','upper95','beta','cluster_se','seeds','strata','trials','raw_p','holm_p'])
    for task in sorted({k[0] for k in groups}):
        adj=0
        for i,(p,*row) in enumerate(sorted(fit(task,j) for j in range(3))):
            adj=max(adj,min(1,(3-i)*p))
            writer.writerow([task,*row,p,adj])
            print(task,row[0],*[round(v,6) for v in row[1:4]],p,adj)
