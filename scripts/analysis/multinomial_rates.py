"""Grouped multinomial logit with seed x generation x operator fixed effects.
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

def fit(task, ref):
    blocks=[]
    for (t,s,g,o),rows in groups.items():
        if task!=t: continue
        v=np.asarray(rows)
        if np.ptp(v[:,0]) and np.count_nonzero(v[:,2:].sum(0))>=2:
            blocks.append((int(s),v))
    v=np.concatenate([a for s,a in blocks])
    x,n=v[:,:2].T
    y=v[:,2:]
    idx=np.repeat(np.arange(len(blocks)),[len(a) for s,a in blocks])
    seeds=np.array([s for s,a in blocks])
    def total(z): return np.bincount(idx,weights=z)
    x=x-(total(n*x)/total(n))[idx]
    counts=np.column_stack([total(u) for u in y.T])
    # Zero-count classes have a limiting intercept of minus infinity.
    with np.errstate(divide='ignore'):
        a=np.log(counts/counts.sum(1,keepdims=True))
    b=np.zeros(3)
    keep=[k for k in range(3) if k!=ref]
    for _ in range(40):
        eta=a[idx]+x[:,None]*b
        prob=np.exp(eta-eta.max(1,keepdims=True))
        prob/=prob.sum(1,keepdims=True)
        resid=y-n[:,None]*prob
        score=np.column_stack([total(u) for u in resid.T])
        slopes=np.column_stack([total(x*u) for u in resid.T])
        h=np.empty((len(blocks),3,3))
        cross=np.empty_like(h)
        raw=np.empty((3,3))
        for i in range(3):
            for j in range(3):
                w=n*prob[:,i]*((i==j)-prob[:,j])
                h[:,i,j]=total(w)
                cross[:,i,j]=total(w*x)
                raw[i,j]=sum(total(w*x*x))
        # Eliminate stratum intercepts, allowing for absent categories.
        inv=np.linalg.pinv(h,hermitian=True,rcond=1e-10)
        proj=cross@inv
        info=raw-(proj@cross).sum(0)
        efficient=slopes-np.einsum('ijk,ik->ij',proj,score)
        bread=np.zeros((3,3))
        ix=np.ix_(keep,keep)
        bread[ix]=np.linalg.inv(info[ix])
        db=bread@efficient.sum(0)
        da=np.einsum('ijk,ik->ij',inv,score-cross@db)
        if max(abs(db).max(),abs(da).max())<1e-10: break
        a+=da
        b+=db
    else: raise RuntimeError('nonconvergence')
    assert abs(score).max()<1e-5 and abs(slopes.sum(0)).max()<1e-5
    clustered=np.array([efficient[seeds==s].sum(0) for s in set(seeds)])
    G=len(clustered)
    assert G==20
    cov=bread@clustered.T@clustered@bread.T*G/(G-1)
    results=[]
    # Two-sided Student t tail via the angular integral.
    def integral(a):
        vals=[a,math.sin(a)]
        for k in range(2,G-1):
            vals.append((math.sin(a)*math.cos(a)**(k-1)+(k-1)*vals[-2])/k)
        return vals[-1]
    for i,j in [(1,2),(0,2),(1,0)]:
        c=np.eye(3)[i]-np.eye(3)[j]
        beta=c@b
        se=math.sqrt(c@cov@c)
        p=1-integral(math.atan(abs(beta/se)/math.sqrt(G-1)))/integral(math.pi/2)
        results.append((p,names[i]+'_vs_'+names[j],math.exp(beta),math.exp(beta-2.0930240544*se),math.exp(beta+2.0930240544*se),beta,se,G,len(blocks),int(n.sum())))
    return results

with (base/'multinomial_tests.csv').open('w') as f:
    writer=csv.writer(f)
    writer.writerow(['task','contrast','ratio_per_10pp','lower95','upper95','beta','cluster_se','seeds','strata','trials','raw_p','holm_p'])
    for task in sorted({k[0] for k in groups}):
        results=fit(task,2)
        for a,b in zip(results,fit(task,0)):
            np.testing.assert_allclose(a[2:],b[2:],atol=1e-9)
        adj=0
        for i,(p,*row) in enumerate(sorted(results)):
            adj=max(adj,min(1,(3-i)*p))
            writer.writerow([task,*row,p,adj])
            print(task,row[0],*[round(v,6) for v in row[1:4]],p,adj)
