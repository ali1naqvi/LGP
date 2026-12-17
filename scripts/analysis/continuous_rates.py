"""Aggregate within-population Spearman correlations across operators and checkpoints."""
import csv
from collections import defaultdict
from statistics import fmean, median
from analyze_ablation import ROOT, signed_rank

base = ROOT/'output/ablation/full/r10_e20/shared_20/analysis_0'
groups = defaultdict(list)
with (base/'checkpoints.csv').open() as stream:
    for r in csv.DictReader(stream):
        if int(r['generation']) == 0:
            continue
        for outcome in ('beneficial','neutral','deleterious'):
            value = r['rho_'+outcome]
            if value:
                groups[r['task'], outcome, r['seed']].append(float(value))

families = defaultdict(lambda: defaultdict(list))
with (base/'continuous_seeds.csv').open('w') as f:
    w = csv.writer(f)
    w.writerow(['task','outcome','seed','defined_groups','mean_rho'])
    for (task,outcome,seed), values in sorted(groups.items()):
        families[task][outcome].append(fmean(values))
        w.writerow([task,outcome,seed,len(values),fmean(values)])

with (base/'continuous_tests.csv').open('w') as f:
    w = csv.writer(f)
    w.writerow(['task','outcome','seeds','positive_seeds','median_rho','p','holm_p'])
    for task, outcomes in families.items():
        assert len(outcomes)==3 and all(len(a)==20 for a in outcomes.values())
        adj = 0
        for i,(p,name) in enumerate(sorted((signed_rank(a),k) for k,a in outcomes.items())):
            adj = max(adj,min(1,(3-i)*p))
            a = outcomes[name]
            w.writerow([task,name,len(a),sum(x>0 for x in a),median(a),p,adj])
