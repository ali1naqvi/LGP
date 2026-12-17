"""Summarize paired effects, with one independent observation per seed."""
import argparse
from collections import Counter, defaultdict
import csv
import math
from pathlib import Path
from statistics import fmean, median
from run_ablation import GENERATIONS, ROOT


def ranks(values):
    below, lookup = 0, {}
    for x, count in sorted(Counter(values).items()):
        lookup[x] = below + (count + 1) / 2
        below += count
    return [lookup[x] for x in values]


def spearman(xs, ys):
    center = (len(xs) + 1) / 2
    x, y = ([v-center for v in ranks(a)] for a in (xs, ys))
    scale = math.sqrt(sum(v*v for v in x)*sum(v*v for v in y))
    return sum(a*b for a, b in zip(x, y))/scale if scale else None


def signed_rank(values):
    """Exact two-sided sign permutation of nonzero midranks, including ties."""
    vals = [v for v in values if v]
    weights = [round(2*r) for r in ranks(list(map(abs, vals)))]
    observed = abs(sum(w if v > 0 else -w for w, v in zip(weights, vals)))
    counts = {0: 1}
    for w in weights:
        nxt = Counter()
        for total, n in counts.items():
            nxt[total+w] += n
            nxt[total-w] += n
        counts = nxt
    return sum(n for t, n in counts.items() if abs(t) >= observed) / (2**len(vals))


def summarize(path, epsilon, writer, task):
    groups = defaultdict(list)
    with path.open() as stream:
        for row in csv.DictReader(stream):
            key = (row['seed'], row['generation'], row['team'], row['parent'],
                   row['operator'], float(row['rate']))
            effects = groups[key]
            if int(row['eligible']):
                effects.append(float(row['delta']))
    samples = defaultdict(list)
    for key, effects in groups.items():
        n = len(effects)
        if n:
            bad = sum(x < -epsilon for x in effects)
            good = sum(x > epsilon for x in effects)
            stats = (bad/n, good/n, (n-bad-good)/n, fmean(effects))
            samples[key[4]].append((key[5], *stats))
        else:
            stats = (None,)*4
        writer.writerow((task, *key, n, *stats))
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', nargs='?', type=Path, default=ROOT/'output/ablation/full/r20_e20')
    parser.add_argument('--epsilon', type=float, default=0)
    args = parser.parse_args()
    if not math.isfinite(args.epsilon) or args.epsilon < 0:
        parser.error('epsilon must be finite and nonnegative')
    folders = sorted(args.folder.glob('*/seed_*'))
    if not folders:
        parser.error('no results')
    out = args.folder / f'analysis_{args.epsilon}'
    out.mkdir(exist_ok=True)
    metrics = ('deleterious', 'beneficial', 'neutral', 'mean_delta')
    tests = defaultdict(list)
    with (out/'individuals.csv').open('w') as a, (out/'checkpoints.csv').open('w') as b, (out/'seeds.csv').open('w') as c:
        individuals, checkpoints, seeds = map(csv.writer, (a,b,c))
        individuals.writerow(('task','seed','generation','team','parent','operator','rate','eligible_reps',*metrics))
        checkpoints.writerow(('task','seed','generation','operator','n','mean_rate',*metrics,*('rho_'+m for m in metrics)))
        seeds.writerow(('task','seed','operator','metric','defined_checkpoints','mean_rho'))
        for folder in folders:
            task, seed = folder.parent.name, folder.name[5:]
            paths = [folder/f'g{g}.csv' for g in GENERATIONS]
            if not all(p.exists() for p in paths):
                print('Skipping incomplete seed', folder)
                continue
            correlations = defaultdict(list)
            for g, path in zip(GENERATIONS, paths):
                for op, rows in summarize(path, args.epsilon, individuals, task).items():
                    rates, *ys = zip(*rows)
                    rs = [spearman(rates, y) for y in ys]
                    checkpoints.writerow((task, seed, g, op, len(rows), fmean(rates), *map(fmean, ys), *rs))
                    for m, r in zip(metrics, rs):
                        if r is not None:
                            correlations[op, m].append(r)
            for (op, m), rs in correlations.items():
                seeds.writerow((task, seed, op, m, len(rs), fmean(rs)))
                tests[task, op, m].append(fmean(rs))
    with (out/'tests.csv').open('w') as stream:
        writer = csv.writer(stream)
        writer.writerow(('task','operator','metric','n_seeds','median_rho','p','holm_p'))
        for metric in metrics:
            family = sorted((signed_rank(v), k, v) for k, v in tests.items() if k[2]==metric)
            adjusted = 0
            for i, (p, key, values) in enumerate(family):
                adjusted = max(adjusted, min(1, (len(family)-i)*p))
                writer.writerow((*key,len(values),median(values),p,adjusted))
    print(out)


if __name__ == '__main__':
    main()
