"""Compare upper and lower rate quartiles among eligible parents."""
import csv
from itertools import groupby
from collections import defaultdict, Counter
from statistics import fmean
from analyze_ablation import ROOT, signed_rank

base = ROOT/'output/ablation/full/r10_e20/shared_20/analysis_0'
metrics = ['deleterious','beneficial','neutral']

def tail(rows):
    # Split the boundary weight equally over all tied parents.
    n = len(rows)/4
    cut = rows[(len(rows)-1)//4][0]
    i = next(j for j,r in enumerate(rows) if r[0]==cut)
    j = next((j for j in range(i,len(rows)) if rows[j][0]!=cut),len(rows))
    return [(sum(v[:i])+(n-i)*fmean(v[i:j]))/n for v in zip(*rows[:j])]

counts=defaultdict(Counter)
seeds=defaultdict(list)
with (base/'individuals.csv').open() as f, (base/'quartile_groups.csv').open('w') as out:
    w=csv.writer(out)
    w.writerow(['task','seed','generation','operator','eligible']+
               [a+'_'+m for a in ('low','high') for m in ['rate']+metrics])
    for (task,seed,g),group in groupby(csv.reader(f),lambda r:tuple(r[:3])):
        if g in ('generation','0'): continue
        ops=defaultdict(list)
        for r in group:
            if int(r[7]): ops[r[5]].append(tuple(map(float,[r[6],*r[8:11]])))
        for op in ('delete','insert','swap','point'):
            rows=sorted(ops[op])
            if not rows:
                counts[task]['ineligible']+=1
                continue
            k=(len(rows)-1)//4
            if rows[k][0]==rows[-1-k][0]:
                counts[task]['overlap']+=1
                continue
            lo,hi=tail(rows),tail(rows[::-1])
            assert hi[0]>lo[0] and all(abs(sum(a[1:])-1)<1e-9 for a in [lo,hi])
            seeds[task,seed].append(lo+hi)
            counts[task]['used']+=1
            w.writerow([task,seed,g,op,len(rows),*lo,*hi])
with (base/'quartile_tests.csv').open('w') as out:
    w=csv.writer(out)
    w.writerow(['task','outcome','seeds','low_pct','high_pct','difference_pp','p','holm_p'])
    for task in counts:
        a=[list(map(fmean,zip(*v))) for (t,s),v in seeds.items() if t==task]
        print(task,counts[task],len(a))
        tests=[]
        for i,m in enumerate(metrics,1):
            d=[round(100*(v[i+4]-v[i]),10) for v in a]
            tests.append((signed_rank(d),m,100*fmean(v[i] for v in a),100*fmean(v[i+4] for v in a),fmean(d)))
        adj=0
        for i,(p,m,l,h,d) in enumerate(sorted(tests)):
            adj=max(adj,min(1,(3-i)*p))
            print(m,l,h,d,p,adj)
            w.writerow([task,m,len(a),l,h,d,p,adj])
