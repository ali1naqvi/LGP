"""Offline paired ablations. See ablation.md for usage and output definitions."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import tempfile

from run_neutrality_pilot import ROOT, build, deterministic_seed

TASKS = ('acrobot', 'pendulum', 'mountaincar_continuous', 'reacher')
GENERATIONS = range(0, 5001, 1000)


def checkpoints(folder):
    groups = {}
    for gen in GENERATIONS:
        groups[gen] = {int(p.name.split('.')[2]): p
                       for p in folder.glob(f'cp.{gen}.*.0.rslt')
                       if p.name.split('.')[2].isdigit() and p.stat().st_size}
    matched = sorted(set.intersection(*(set(g) for g in groups.values())))
    if not matched:
        raise ValueError(f'No six-checkpoint matches in {folder}')
    return [(s, g, groups[g][s]) for s in matched for g in GENERATIONS]


def compile_worker(reacher):
    flags, links = [], []
    if reacher:
        flags = ['-DWITH_REACHER', '-Isrc/environments/mujoco']
        sdk = os.environ.get('MUJOCO_DIR') or os.environ.get('MUJOCO')
        if sdk:
            root = Path(sdk).resolve()
            flags.append(f'-I{root}/include')
            links.extend([f'-L{root}/lib', f'-Wl,-rpath,{root}/lib'])
        links.extend(['-lmujoco', '-lglfw'])
    return build(assay='ablation_worker', extra_flags=flags, extra_links=links)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tasks', choices=TASKS, nargs='+', default=TASKS)
    parser.add_argument('--plan', action='store_true')
    parser.add_argument('--pilot', action='store_true', help='first parent of first matched seed, all six generations')
    parser.add_argument('--jobs', type=int, default=1)
    parser.add_argument('--max-seeds', type=int, help='lowest complete seed IDs shared by all four environments')
    parser.add_argument('--repetitions', type=int, default=20)
    parser.add_argument('--index', type=int, help='zero-based checkpoint job (e.g. SLURM array index)')
    parser.add_argument('--output', type=Path, default=ROOT / 'output/ablation')
    parser.add_argument('--worker', type=Path, help='already compiled executable')
    parser.add_argument('--build-only', action='store_true')
    args = parser.parse_args()
    if min(args.jobs, args.repetitions) < 1:
        parser.error('jobs and repetitions must be positive')
    if args.build_only:
        print(compile_worker('reacher' in args.tasks))
        return
    jobs = []
    out = args.output.resolve() / ('pilot' if args.pilot else 'full') / f'r{args.repetitions}_e20'
    available = {}
    for task in TASKS if args.max_seeds is not None else dict.fromkeys(args.tasks):
        name = task + '_execution_modified_rates' + ('_regular' if task == 'reacher' else '')
        available[task] = name, checkpoints(ROOT / 'experiments' / name / 'checkpoints')
    selected = None
    if args.max_seeds is not None:
        common = set.intersection(*({s for s, _, _ in rows} for _, rows in available.values()))
        if not 1 <= args.max_seeds <= len(common):
            parser.error(f'choose between 1 and {len(common)} shared seeds')
        selected = set(sorted(common)[:args.max_seeds])
        out = out / f'shared_{args.max_seeds}'
    for task in dict.fromkeys(args.tasks):
        name, rows = available[task]
        if selected is not None:
            rows = [row for row in rows if row[0] in selected]
        if args.pilot:
            rows = rows[:6]
        print(task, 'matched seeds', sorted({s for s, _, _ in rows}), flush=True)
        for seed, gen, cp in rows:
            dest = out / task / f'seed_{seed}' / f'g{gen}.csv'
            jobs.append((task, ROOT / 'configs' / (name + '.yaml'), seed, gen, cp, dest))
    print(len(jobs), 'checkpoint jobs in', out, flush=True)
    if args.index is not None:
        if not 0 <= args.index < len(jobs):
            parser.error('invalid index')
        jobs = [jobs[args.index]]
        print(jobs[0][-1])
    if args.plan:
        return
    jobs = [j for j in jobs if not j[-1].exists()]
    if not jobs:
        return
    worker = args.worker.resolve() if args.worker else compile_worker('reacher' in args.tasks)

    def run(job):
        task, config, seed, gen, cp, dest = job
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            path = Path(tmp) / 'raw.csv'
            cmd = [worker, config, cp, seed, gen, int(args.pilot), args.repetitions,
                   deterministic_seed(task, seed, gen), path]
            subprocess.run(list(map(str, cmd)), cwd=tmp, env=dict(os.environ, TPG=str(ROOT)), check=True)
            with path.open() as stream:
                if sum(1 for _ in stream) != 1 + (1 if args.pilot else 1000)*4*args.repetitions:
                    raise ValueError(f'Incomplete results for {cp}')
            path.replace(dest)
        print('Completed', dest, flush=True)

    with ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(run, jobs))


if __name__ == '__main__':
    main()
