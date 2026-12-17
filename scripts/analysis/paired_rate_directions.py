"""Match opposite slopes at similar starting rates within each operator and run."""
import csv
from collections import defaultdict
from itertools import combinations, product
from statistics import fmean, median
from analyze_ablation import ROOT, signed_rank

base = ROOT/'output/ablation/full/r10_e20/shared_20/analysis_0'
out = base/'paired_directions'
out.mkdir(exist_ok=True)
metrics = ['deleterious','beneficial','neutral','gain_size','loss_size']
fields = ['task','window','seed','operator']
rows = {}
for source in ['slopes_magnitudes','slopes_outcomes']:
    with (base/source/'slopes.csv').open() as stream:
        for r in csv.DictReader(stream):
            key = tuple(r[k] for k in fields+['generation'])
            record = rows.setdefault(key,{})
            assert all(record[k]==r[k] for k in record.keys() & r.keys())
            record.update(r)

def save(name, header, data):
    with (out/name).open('w') as f:
        w=csv.writer(f)
        w.writerow(header)
        w.writerows(data)

def match(group):
    up=[r for r in group if float(r['slope_per_generation'])>0]
    down=[r for r in group if float(r['slope_per_generation'])<0]
    edges=[]
    for a,b in product(up,down):
        distance=abs(round(float(a['start'])*1e6)-round(float(b['start'])*1e6))
        if distance<=50000:
            edges.append((distance,a,b))
    # At most four checkpoints. Maximize pair count, then minimize total distance.
    for n in range(min(len(up),len(down)),0,-1):
        valid=[c for c in combinations(edges,n)
               if len({r['generation'] for _,a,b in c for r in (a,b)})==2*n]
        if valid:
            return min(valid,key=lambda c:sum(e[0] for e in c))
    return []

groups=defaultdict(list)
for key,r in sorted(rows.items()):
    if int(r['generation']) and all(r[m] for m in metrics):
        groups[key[:-1]].append(r)
pairs=[]
runs=defaultdict(list)
for key,group in groups.items():
    differences=[]
    for distance,a,b in match(group):
        diff=[(float(a[m])-float(b[m]))*(100 if i<3 else 1) for i,m in enumerate(metrics)]
        pairs.append((*key,a['generation'],b['generation'],a['start'],b['start'],*diff))
        differences.append(diff)
    if differences:
        runs[key[:3]].append(list(map(fmean,zip(*differences))))
save('pairs.csv',fields+['up_gen','down_gen','up_start','down_start']+metrics,pairs)
seeds=[]
families=defaultdict(list)
for key,values in runs.items():
    diff=[round(fmean(x),12) for x in zip(*values)]
    seeds.append((*key,len(values),*diff))
    families[key[:2]].append(diff)
save('seeds.csv',fields[:3]+['operators']+metrics,seeds)
tests=[]
assert len(families)==12
for key,values in families.items():
    cols=list(zip(*values))
    ps=list(map(signed_rank,cols))
    adjusted=[0]*len(ps)
    previous=0
    for j,i in enumerate(sorted(range(len(ps)),key=ps.__getitem__)):
        previous=max(previous,min(1,ps[i]*(len(ps)-j)))
        adjusted[i]=previous
    count=sum(r[:2]==key for r in pairs)
    print(*key,len(values),count,*[f'{median(x):+.3f} ({p:.4f})' for x,p in zip(cols,adjusted)])
    for m,x,p,q in zip(metrics,cols,ps,adjusted):
        tests.append((*key,m,count,len(x),median(x),p,q))
save('tests.csv',fields[:2]+['measure','pairs','seeds','median_up_minus_down','p','holm_p'],tests)
