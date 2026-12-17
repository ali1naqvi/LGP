"""Estimated passage of a fixed score cutoff calibrated to next-generation turnover."""
import csv
from collections import defaultdict
from statistics import fmean
from analyze_ablation import ROOT, signed_rank

base=ROOT/'output/ablation/full/r10_e20/shared_20'
out=base/'analysis_0'
names=['shuffle','fixed_0.1','disabled','fixed_0.5','fixed_0.9','always']
results=defaultdict(list)
def evaluate(path, survivors):
    # One baseline score per reproduction event; ineligible toggles have zero effect.
    events=[]
    rates=defaultdict(list)
    with path.open() as stream:
        rows=csv.reader(stream)
        next(rows)
        for first in rows:
            group=[first,next(rows),next(rows),next(rows)]
            scores=set()
            pairs=[]
            for k,r in enumerate(group):
                assert r[:5]==first[:5] and r[5]==('swap','delete','insert','point')[k]
                p=float(r[6])
                rates[k].append(p)
                if r[8]=='1':
                    on,off=float(r[9]),float(r[10])
                    scores.add(on if int(r[7])&(1<<k) else off)
                    pairs.append((p,on,off))
                else:
                    pairs.append((p,None,None))
            assert len(scores)==1
            events.append((scores.pop(),pairs))
    assert len(events)==10000
    scores=sorted((x for x,_ in events),reverse=True)
    count=survivors*50
    cut=scores[max(count-1,0)]
    tie=(count-sum(x>cut for x in scores))/scores.count(cut)
    assert 0<=tie<=1
    def passprob(x):
        return tie if x==cut else float(x>cut)
    diffs=[[] for _ in range(4)]
    for _,pairs in events:
        for k,(p,on,off) in enumerate(pairs):
            d=0 if on is None else passprob(on)-passprob(off)
            diffs[k].append(d)
    for k,d in enumerate(diffs):
        p=fmean(rates[k])
        pd=fmean(a*b for a,b in zip(rates[k],d))
        yield [100*(pd-q*fmean(d)) for q in [p,.1,0,.5,.9,1]]

for task in ['acrobot','pendulum','mountaincar_continuous','reacher']:
    exp=task+'_execution_modified_rates'+('_regular' if task=='reacher' else '')
    for folder in sorted((base/task).glob('seed_*')):
        seed=folder.name[5:]
        with (ROOT/'experiments'/exp/'logs/removal'/f'removal.{seed}.0.csv').open() as f:
            for row in csv.DictReader(f):
                g=int(row['generation'])-1
                if g not in (1000,2000,3000,4000):continue
                assert int(row['num_deleted'])==200 and int(row['num_elite_teams'])==1000
                n=int(row['num_old_deleted'])
                estimates=list(evaluate(folder/f'g{g}.csv',n))
                results[task,seed].append([g,n/200,*map(fmean,zip(*estimates))])
    print(task,'done',flush=True)
with (out/'survival_proxy_checkpoints.csv').open('w') as f:
    w=csv.writer(f);w.writerow(['task','seed','generation','observed_survival_fraction',*names])
    for key,rows in results.items():
        for row in rows:w.writerow([*key,*row])
tests=[]
for t in sorted(set(t for t,s in results)):
    a=[list(map(fmean,zip(*v)))[1:] for (e,s),v in results.items() if e==t]
    print(t,len(a),sum(len(v) for (e,s),v in results.items() if e==t),fmean(x[0] for x in a))
    for m,v in zip(names,list(zip(*a))[1:]):
        tests.append((signed_rank([round(x,12) for x in v]),t,m,len(a),fmean(v)))
assert len(tests)==24
adj=0
with (out/'survival_proxy_tests.csv').open('w') as f:
    w=csv.writer(f);w.writerow(['task','alternative','seeds','evolved_minus_alternative_pp','p','holm_p'])
    for j,(p,t,m,n,v) in enumerate(sorted(tests)):
        adj=max(adj,min(1,p*(len(tests)-j)))
        print(t,m,round(v,4),round(adj,6))
        w.writerow([t,m,n,v,p,adj])
