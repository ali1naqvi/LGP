"""Stage-adjusted slope and matched direction analyses. Requires numpy."""
from pathlib import Path
from collections import defaultdict
import csv, math, functools
import numpy as np

base=Path(__file__).resolve().parents[2]/'output/ablation/full/r10_e20/shared_20/analysis_0'
metrics=['deleterious','beneficial','neutral','gain_size','loss_size']
data=defaultdict(dict)
for source in ['outcomes','magnitudes']:
    with (base/f'slopes_{source}/slopes.csv').open() as f:
        for r in csv.DictReader(f):
            k=tuple(r[i] for i in ('task','window','generation','operator','seed'))
            assert all(r[i]==v for i,v in data[k].items() if i in r)
            data[k].update(r)
groups=defaultdict(list)
for k,r in sorted(data.items()):
    if int(k[2]) and all(r[m] for m in metrics):
        groups[k[:2]].append(r)

def pvalue(t,df):
    # Two-sided Student t tail by integrating cos(theta) ** (df-1).
    a=math.atan(abs(t)/math.sqrt(df))
    def integral(b):
        v=[b,math.sin(b)]
        for j in range(2,df):
            v.append((math.sin(b)*math.cos(b)**(j-1)+(j-1)*v[j-2])/j)
        return v[df-1]
    return max(0.,1-integral(a)/integral(math.pi/2))

def match(rows):
    # Optimal noncrossing assignment for absolute distances on a line.
    def side(sign):
        return sorted((round(float(r['start'])*1e6),int(r['seed'])) for r in rows
                      if sign*float(r['slope_per_generation'])>0)
    a,b=side(1),side(-1)
    @functools.lru_cache(None)
    def solve(i,j):
        if i==len(a) or j==len(b): return 0,0,()
        best=min(solve(i+1,j),solve(i,j+1))
        gap=abs(a[i][0]-b[j][0])
        if gap<=50000:
            n,c,p=solve(i+1,j+1)
            best=min(best,(n-1,c+gap,((a[i][1],b[j][1]),)+p))
        return best
    lookup={int(r['seed']):r for r in rows}
    return [(lookup[u],lookup[d]) for u,d in solve(0,0)[2]]

def mixed(x,y,z):
    # Profile REML over random-intercept to residual variance ratio.
    n,p=x.shape
    w=np.column_stack((x,y))
    gram=w.T@w
    totals=z.T@w
    counts=z.sum(0)
    def fit(a):
        ratio=math.expm1(a)
        g=gram-totals.T@((ratio/(1+ratio*counts))[:,None]*totals)
        h=g[:-1,:-1]
        beta=np.linalg.solve(h,g[:-1,-1])
        var=(g[-1,-1]-g[-1,:-1]@beta)/(n-p)
        obj=(n-p)*math.log(var)+np.log1p(ratio*counts).sum()+np.linalg.slogdet(h)[1]
        return obj,beta[-1],math.sqrt(var*np.linalg.inv(h)[-1,-1]),ratio
    lo,hi=0.,15.
    for _ in range(60):
        a,b=(2*lo+hi)/3,(lo+2*hi)/3
        if fit(a)[0]<fit(b)[0]: hi=b
        else: lo=a
    return min(fit(0),fit((lo+hi)/2))

tests=[]
pairs=[]
def report(key,method,n,ns,est,se,ratios):
    ps=[pvalue(v/e,ns-1) for v,e in zip(est,se)]
    adj=0
    result={}
    for j,i in enumerate(np.argsort(ps)):
        adj=max(adj,min(1,(5-j)*ps[i]))
        tests.append((*key,method,metrics[i],n,ns,est[i],se[i],ps[i],adj,ratios[i]))
        result[i]=adj
    print(*key,method,n,ns,*[f'{result[i]:.4f}' for i in range(5)])
    for i in range(5):
        if result[i]<.05: print(metrics[i],est[i],ps[i])
for key,rows in groups.items():
    seeds=sorted(set(r['seed'] for r in rows))
    def dummy(col):
        return np.array([[float(r[col]==v) for v in sorted(set(q[col] for q in rows))] for r in rows])
    z=dummy('seed')
    y=np.array([float(r['slope_per_generation']) for r in rows])*10000
    x=np.column_stack((np.ones(len(y)),dummy('generation')[:,1:],dummy('operator')[:,1:],[float(r['start']) for r in rows]))
    estimates=[]
    for m in metrics:
        v=np.array([float(r[m]) for r in rows])
        estimates.append(mixed(np.column_stack((x,(v-v.mean())/v.std())),y,z))
    _,est,se,ratios=zip(*estimates)
    report(key,'mixed',len(y),len(seeds),est,se,ratios)
    def contrast(drop=None):
        strata=defaultdict(list)
        for r in rows:
            if r['seed']!=drop:
                strata[r['generation'],r['operator']].append(r)
        diffs=[]
        for k,rs in strata.items():
            for u,d in match(rs):
                diff=[(float(u[m])-float(d[m]))*(100 if i<3 else 1) for i,m in enumerate(metrics)]
                diffs.append(diff)
                if drop is None:
                    pairs.append((*key,*k,u['seed'],d['seed'],u['start'],d['start'],*diff))
        return np.mean(diffs,axis=0),len(diffs)
    est,n=contrast()
    jack=np.array([contrast(s)[0] for s in seeds])
    se=jack.std(axis=0)*math.sqrt(len(seeds)-1)
    report(key,'matched',n,len(seeds),est,se,['']*5)
assert len(tests)==120
for name,fields,results in [('stage_tests',['method','metric','n_rows_or_pairs','n_input_seeds','estimate','se','p','holm_p','variance_ratio'],tests),('cross_seed_pairs',['generation','operator','up_seed','down_seed','up_rate','down_rate',*metrics],pairs)]:
    with (base/(name+'.csv')).open('w') as f:
        w=csv.writer(f)
        w.writerow(['task','window',*fields])
        w.writerows(results)
