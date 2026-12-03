"""Plan, run and summarize the stable checkpoint trajectory assay on Slurm."""
import argparse
import csv
import fcntl
import gzip
import json
import math
import os
import re
from pathlib import Path
import shutil
import subprocess
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from statistics import mean

from run_neutrality_pilot import ROOT, build, digest

VARIANTS = ["pendulum_execution_modified_rates", "mountaincar_continuous_execution_modified_rates",
            "acrobot_execution_modified_rates"]
EDITS = 50
BLOCK = 25
PLAN = "manifest.json"
METRICS = ("mean_delta", "improved", "fitness_neutral", "worsened", "action_neutral", "parent_rate", "distinct_behaviors", "distinct_nonparent_behaviors")


def config(variant):
    name = variant + ".yaml"
    return next(p for p in (ROOT / "configs" / name, ROOT / "configs/done" / name) if p.is_file())


def checkpoint(variant, seed, generation):
    return ROOT / "experiments" / variant / "checkpoints" / f"cp.{generation}.{seed}.0.rslt"


def plan(selected=None):
    inventory = defaultdict(lambda: defaultdict(list))
    for variant in VARIANTS:
        folder = ROOT / "experiments" / variant / "checkpoints"
        for path in folder.glob("cp.*.0.rslt"):
            match = re.fullmatch(r"cp\.(\d+)\.(\d+)\.0\.rslt", path.name)
            if match:
                generation, seed = map(int, match.groups())
                if generation % 100 == 0 and 1 <= seed <= 20 and path.is_file():
                    inventory[generation][variant].append(seed)
    generations = sorted(inventory if selected is None else set(selected))
    if not generations:
        raise ValueError("No 100-generation training checkpoints found")
    plans = []
    for generation in generations:
        jobs = [(v, sorted(inventory[generation][v])) for v in VARIANTS]
        for variant, seeds in jobs:
            missing = sorted(set(range(1, 21)) - set(seeds))
            print(f"generation {generation}, {variant}: {len(seeds)}/20 seeds; missing {missing}")
        plans.append((generation, jobs))
    return plans


def publish(path, fields, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        writer.writerows(rows)
    tmp.replace(path)


def submit(out, jobs, generation, edits_per_operator=EDITS):
    jobs = [(v, seeds) for v, seeds in jobs if seeds]
    if not jobs:
        raise ValueError(f"No checkpoints for generation {generation}")
    worker = build(stable=True)
    manifest = {"generation": generation, "edits_per_operator": edits_per_operator, "worker": digest(worker), "cohorts": {}}
    for variant, seeds in jobs:
        manifest["cohorts"][variant] = {"config": digest(config(variant)), "seeds": {
            str(s): digest(checkpoint(variant, s, generation)) for s in seeds}}
    out.mkdir(parents=True, exist_ok=True)
    path = out / PLAN
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError("Inputs changed; use a new output directory.")
    path.write_text(json.dumps(manifest, indent=2))
    arrays = []
    for variant, seeds in jobs:
        response = subprocess.check_output(["sbatch", "--parsable", f"--array=0-{len(seeds)*40-1}%16",
                        str(ROOT / "scripts/run/stable-endpoint.slurm"), str(out), variant], text=True)
        job = response.strip().split(";")[0]
        arrays.append(job)
        print(f"Submitted {variant}: {job}", flush=True)
    subprocess.run(["sbatch", "--dependency=afterok:" + ":".join(arrays), "--cpus-per-task=1",
                    str(ROOT / "scripts/run/stable-endpoint.slurm"), str(out), "summarize"], check=True)


def result_dir(out, variant, seed):
    return out / variant / f"seed_{seed}"


def task(out, variant, index):
    manifest = json.loads((out / PLAN).read_text())
    meta = manifest["cohorts"][variant]
    seed = sorted(map(int, meta["seeds"]))[index // 40]
    worker = ROOT / "build/stable-endpoint/neutrality_worker"
    cp, cfg = checkpoint(variant, seed, manifest["generation"]), config(variant)
    if (digest(worker), digest(cp), digest(cfg)) != (manifest["worker"], meta["seeds"][str(seed)], meta["config"]):
        raise ValueError("Worker or inputs differ from manifest")
    dest = result_dir(out, variant, seed)
    dest.mkdir(parents=True, exist_ok=True)
    start = index % 40 * BLOCK
    with (dest / f"block_{start}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        def one(parent):
            final = dest / f"parent_{parent:04}.csv.gz"
            rates = dest / f"parent_{parent:04}.rates.csv.gz"
            if final.exists() and rates.exists():
                return
            with tempfile.TemporaryDirectory(dir=os.environ.get("SLURM_TMPDIR")) as tmp:
                raw = Path(tmp) / "results.csv"
                subprocess.run([worker, "stable-endpoint", cfg, cp, str(seed), "1", raw,
                                str(manifest["edits_per_operator"]), str(parent), str(manifest["generation"])], check=True)
                partial_rates = rates.with_suffix(".partial")
                with Path(str(raw) + ".rates").open("rb") as src, gzip.open(partial_rates, "wb", compresslevel=1) as dst:
                    shutil.copyfileobj(src, dst)
                partial_rates.replace(rates)
                partial = final.with_suffix(".partial")
                with raw.open("rb") as src, gzip.open(partial, "wb", compresslevel=1) as dst:
                    shutil.copyfileobj(src, dst)
                partial.replace(final)
        with ThreadPoolExecutor(int(os.environ.get("SLURM_CPUS_PER_TASK", 1))) as pool:
            list(pool.map(one, range(start, start + BLOCK)))


def summarize(out):
    manifest = json.loads((out / PLAN).read_text())
    cohorts = manifest["cohorts"]
    rows = []
    for variant, meta in cohorts.items():
        for seed in meta["seeds"]:
            operators = defaultdict(list)
            ids = set()
            for parent in range(1000):
                path = result_dir(out, variant, seed) / f"parent_{parent:04}.csv.gz"
                by_op = defaultdict(list)
                with gzip.open(path, "rt") as stream:
                    for row in csv.DictReader(stream):
                        by_op[row["operator"]].append(row)
                rates_path = path.with_name(f"parent_{parent:04}.rates.csv.gz")
                if rates_path.exists():
                    with gzip.open(rates_path, "rt") as stream:
                        parent_rates = next(csv.DictReader(stream))
                else:
                    parent_rates = {}
                compact = "parent_checkpoint_point" in parent_rates
                parent_ids = ({parent_rates["program"]} if compact else
                              {r["program"] for group in by_op.values() for r in group})
                if len(parent_ids) != 1 or ids.intersection(parent_ids) or len(by_op["point"]) != manifest["edits_per_operator"]:
                    raise ValueError(f"Invalid parent data: {path}")
                ids.update(parent_ids)
                for op, group in by_op.items():
                    n = len(group)
                    delta = [float(r["delta_fitness"]) for r in group]
                    if not all(map(math.isfinite, delta)):
                        raise ValueError(f"Nonfinite fitness in {path}")
                    behaviors = {int(r["behavior_id"]) for r in group}
                    operators[op].append([n, mean(delta), sum(x>0 for x in delta)/n,
                        sum(x==0 for x in delta)/n, sum(x<0 for x in delta)/n,
                        sum(int(r["matching_episodes"])==20 for r in group)/n,
                        float(parent_rates[f"parent_checkpoint_{op}"] if compact else group[0]["parent_rate"]),
                        len(behaviors), len(behaviors - {0})])
            for op, parents in operators.items():
                counts, *metrics = zip(*parents)
                rows.append([variant, seed, op, len(parents), sum(counts), *map(mean, metrics)])
    generation = manifest.get("generation", 5000)
    publish(out / "by_seed.csv", ["generation","variant","seed","operator","parents","edits",*METRICS], [[generation,*row] for row in rows])
    groups = defaultdict(list)
    for variant, seed, op, parents, edits, *metrics in rows:
        groups[variant, op].append(metrics)
    publish(out / "by_environment.csv", ["generation","variant","operator","eligible_seeds",*METRICS],
            [[generation,*key,len(group),*map(mean,zip(*group))] for key,group in groups.items()])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["plan","submit","task","summarize"])
    p.add_argument("--out", type=Path, default=ROOT / "experiments/stable_endpoint")
    p.add_argument("--generation", type=int, action="append", help="Limit plan/submit to this generation (repeatable)")
    p.add_argument("--edits-per-operator", type=int, default=EDITS, help="Independent edits per parent per eligible operator for submit (default: 50)")
    p.add_argument("--variant", choices=VARIANTS)
    p.add_argument("--index", type=int)
    args = p.parse_args()
    if args.edits_per_operator < 1:
        p.error("--edits-per-operator must be positive")
    os.environ["TPG"] = str(ROOT)
    out = args.out.resolve()
    if args.command == "plan": plan(args.generation)
    elif args.command == "submit":
        for generation, jobs in plan(args.generation):
            submit(out / f"gen_{generation}", jobs, generation, args.edits_per_operator)
    elif args.command == "task": task(out, args.variant, args.index)
    else: summarize(out)
