"""Forward slopes across operators for the shared 20-seed ablation."""
import csv
from collections import defaultdict
from statistics import median, fmean
from analyze_ablation import ROOT, spearman, signed_rank, ranks

base = ROOT/'output/ablation/full/r10_e20/shared_20/analysis_0'
import argparse
parser = argparse.ArgumentParser()
group = parser.add_mutually_exclusive_group()
group.add_argument('--magnitudes', action='store_true', help='Mean positive gains and absolute losses among eligible edits')
group.add_argument('--outcomes', action='store_true', help='Use three unconditional outcome probabilities')
args = parser.parse_args()
outcomes = args.outcomes
out = base/('slopes_outcomes' if outcomes else 'slopes')
if args.magnitudes:
    out = base/'slopes_magnitudes'
out.mkdir(exist_ok=True)
ops = dict(swap='swap', delete='delete', insert='add', point='mutate')
metrics = ['deleterious','beneficial','neutral'] if outcomes else ['neutral','conditional_beneficial','mean_delta','deleterious']
if args.magnitudes:
    metrics = ['gain_size','loss_size']

def magnitudes(task, seed, generation):
    # Each eligible paired comparison contributes once, excluding exact ties.
    samples = {op: ([], []) for op in ops}
    path = base.parent/task/f'seed_{seed}'/f'g{generation}.csv'
    with path.open() as f:
        reader = csv.reader(f)
        header = next(reader)
        assert header[5]=='operator' and header[8]=='eligible' and header[-1]=='delta'
        for row in reader:
            if row[8]=='1':
                delta = float(row[-1])
                if delta:
                    samples[row[5]][int(delta<0)].append(abs(delta))
    result = {}
    for op, groups in samples.items():
        result[op] = [fmean(a) if a else None for a in groups]
        counts.append((task,seed,generation,op,*map(len,groups),*result[op]))
    return result

counts = []
effects = defaultdict(dict)
with (base/'checkpoints.csv').open() as f:
    for r in csv.DictReader(f):
        effects[r['task'],int(r['seed']),int(r['generation'])][r['operator']] = r

def save(name, header, rows):
    with (out/name).open('w') as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)

def centered_rank(a):
    return [x-2.5 for x in ranks(a)]

def partial(blocks):
    # Within-checkpoint ranks, pooled within a seed with a common baseline coefficient.
    x,y,z = [[v for block in blocks for v in centered_rank(block[i])] for i in range(3)]
    def dot(a,b):
        return sum(i*j for i,j in zip(a,b))
    def residual(a):
        b = dot(a,z)/dot(z,z) if dot(z,z) else 0
        return [i-b*j for i,j in zip(a,z)]
    a,b = residual(x),residual(y)
    scale = (dot(a,a)*dot(b,b))**0.5
    return dot(a,b)/scale if scale>1e-10 else None

records, checks, errors = [], [], []
blocks = defaultdict(list)
runs = sorted({(t,s) for t,s,g in effects})
assert len(runs)==80
for task,seed in runs:
    exp = task+'_execution_modified_rates'+('_regular' if task=='reacher' else '')
    path = ROOT/'experiments'/exp/'logs/selection'/f'selection.{seed}.0.csv'
    rates = {}
    with path.open() as f:
        reader = csv.reader(f)
        header = next(reader)
        cols = [header.index('elite_avg_output_rate_'+op) for op in ops.values()]
        for row in reader:
            g = int(row[0])
            if g in rates:
                raise ValueError((path,g))
            rates[g] = [float(row[i]) for i in cols]
            assert all(0<=x<=1 for x in rates[g])
    for g in range(0,5000,1000):
        if not all(i in rates for i in range(g,g+201)): continue
        rows = effects[task,seed,g]
        for op,v in zip(ops,rates[g]):
            if op in rows and int(rows[op]['n'])==1000:
                errors.append((abs(float(rows[op]['mean_rate'])-v),task,seed,g,op))
        if args.magnitudes:
            sizes = magnitudes(task,seed,g)
        for w in (50,100,200):
            # Exact integer numerator for six-decimal logged probabilities.
            num = [sum((2*i-w)*round(1e6*rates[g+i][k]) for i in range(w+1)) for k in range(4)]
            den = 1e6*w*(w+1)*(w+2)/6
            values = []
            for op,v,n in zip(ops,rates[g],num):
                a = [None]*len(metrics)
                if args.magnitudes:
                    a = sizes[op]
                elif op in rows:
                    r = rows[op]
                    b,d = float(r['beneficial']),float(r['deleterious'])
                    a = [d,b,float(r['neutral'])] if outcomes else [float(r['neutral']),b/(b+d) if b+d else None,float(r['mean_delta']),d]
                values.append(a)
                records.append((task,seed,g,w,op,v,n/den,*a))
            for metric,y in zip(metrics,zip(*values)):
                rho = spearman(num,y) if None not in y else None
                checks.append((task,seed,g,w,metric,rho))
                if rho is not None:
                    blocks[task,w,metric,seed].append((num,y,rates[g],g,rho))
print('alignment',len(errors),max(errors),sum(e[0]>0.00000051 for e in errors))
if args.magnitudes:
    save('sizes.csv',['task','seed','generation','operator','gains','losses',*metrics],counts)
save('slopes.csv',['task','seed','generation','window','operator','start','slope_per_generation',*metrics],records)
save('correlations.csv',['task','seed','generation','window','metric','rho'],checks)
seeds,tests=[],[]
for mode in ('primary','omit_initial','adjust_start_omit_initial'):
    groups=defaultdict(list)
    for (t,w,m,s),bs in sorted(blocks.items()):
        use=[b for b in bs if mode=='primary' or b[3]]
        if not use: continue
        est=partial(use) if mode.startswith('adjust') else fmean(b[4] for b in use)
        if est is None: continue
        est=round(est,10)
        groups[t,w,m].append(est)
        seeds.append((mode,t,w,m,s,len(use),est))
    assert len(groups)==12*len(metrics) and all(len(x)>0 for x in groups.values())
    adj=0
    for i,(p,key) in enumerate(sorted((signed_rank(a),k) for k,a in groups.items())):
        adj=max(adj,min(1,(len(groups)-i)*p))
        a=groups[key]
        tests.append((mode,*key,len(a),median(a),p,adj))
        if i<2 or adj<.05: print(mode,key,median(a),p,adj)
save('seeds.csv',['analysis','task','window','metric','seed','n_checkpoints','rho'],seeds)
save('tests.csv',['analysis','task','window','metric','n','median_rho','p','holm_p'],tests)

# Exploratory Holm adjustment within each task and forward window.
families = defaultdict(list)
for row in tests:
    families[row[:3]].append(row)
local = []
for family in families.values():
    assert len(family) == len(metrics)
    adjusted = 0
    for i, row in enumerate(sorted(family, key=lambda r: r[6])):
        adjusted = max(adjusted, min(1, (len(family)-i)*row[6]))
        local.append((*row[:7], adjusted))
save('tests_holm_by_window.csv',['analysis','task','window','metric','n','median_rho','p','holm_p'],sorted(local))
