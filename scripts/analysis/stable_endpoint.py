"""Plan, run and summarize the stable checkpoint trajectory assay on Slurm."""
import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import os
import re
from pathlib import Path
import sqlite3
from contextlib import closing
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


def inspect_checkpoint(path, generation, seed):
    data = path.read_bytes()
    header = data.split(b"\n", 3)
    if (len(header) < 4 or header[0] != f"seed_tpg:{seed}".encode()
            or header[2] != f"t:{generation}".encode()):
        raise ValueError("incorrect seed or generation header")
    if not data.rstrip().endswith(b"\nend"):
        raise ValueError("incomplete checkpoint")
    if data.count(b"\nteam:") != 1000 or data.count(b"\nRegisterMachine:") != 1000:
        raise ValueError("expected 1000 teams and programs")
    return hashlib.sha256(data).hexdigest()


def plan(selected=None, report=None):
    generations = sorted(set(selected)) if selected else range(0, 5001, 100)
    cohorts, rows = {}, []
    for generation in generations:
        jobs = {}
        for variant in VARIANTS:
            seeds, missing, invalid = {}, [], []
            for seed in range(1, 21):
                path = checkpoint(variant, seed, generation)
                try:
                    seeds[str(seed)] = inspect_checkpoint(path, generation, seed)
                    status = "available"
                except FileNotFoundError:
                    missing.append(seed)
                    status = "missing"
                except (OSError, ValueError) as exc:
                    invalid.append(seed)
                    status = str(exc)
                    print(f"Skipping {path}: {exc}")
                rows.append([generation, variant, seed, status, seeds.get(str(seed), "")])
            print(f"generation {generation}, {variant}: {len(seeds)}/20 seeds; "
                  f"missing {missing}; invalid {invalid}")
            if seeds:
                jobs[variant] = {"config": digest(config(variant)), "seeds": seeds}
        if jobs:
            cohorts[generation] = jobs
    if report:
        report.parent.mkdir(parents=True, exist_ok=True)
        publish(report, ["generation", "variant", "seed", "status", "sha256"], rows)
        print(f"Checkpoint inventory: {report}")
    if not cohorts:
        raise ValueError("No usable training checkpoints found")
    if any(g not in cohorts for g in selected or []):
        raise ValueError("An explicitly requested generation has no usable checkpoints")
    print(f"Available generations: {list(cohorts)}")
    if len(cohorts) == 1:
        print("WARNING: only one generation available, so temporal changes cannot be estimated.")
    return cohorts


def publish(path, fields, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        writer.writerows(rows)
    tmp.replace(path)


def stream_parent(worker, cfg, cp, seed, generation, parent, edits):
    result = subprocess.run(
        [worker, "stable-endpoint", cfg, cp, str(seed), "1", "-", str(edits),
         str(parent), str(generation)], check=True, stdout=subprocess.PIPE, text=True)
    rows = csv.DictReader(io.StringIO(result.stdout))
    return summarize_edits(rows, {}, {"edits_per_operator": edits}, f"{cp}, parent {parent}")


def smoke_tests(cohorts, worker):
    for variant in VARIANTS:
        available = sorted(g for g, jobs in cohorts.items() if variant in jobs)
        if not available:
            print(f"Skipping {variant}: no usable checkpoints")
            continue
        for generation in sorted({available[0], available[-1]}):
            meta = cohorts[generation][variant]
            seed = min(map(int, meta["seeds"]))
            cp, cfg = checkpoint(variant, seed, generation), config(variant)
            if digest(cp) != meta["seeds"][str(seed)] or digest(cfg) != meta["config"]:
                raise ValueError(f"Smoke test inputs changed: {cp}")
            print(f"Testing {variant}, generation {generation}, seed {seed}", flush=True)
            args = worker, cfg, cp, seed, generation, 0, 2
            first = stream_parent(*args)
            if first != stream_parent(*args):
                raise ValueError(f"Non-reproducible neutrality summary: {cp}")
            print(f"Passed: program {first[0]}, operators {sorted(first[1])}", flush=True)


def prepare(out, manifest):
    out.mkdir(parents=True, exist_ok=True)
    path = out / PLAN
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError("Inputs changed; use a new output directory.")
    if not path.exists():
        path.write_text(json.dumps(manifest, indent=2))


def submit(out, cohorts):
    # One array slot per environment/seed, independent of checkpoint count.
    script = str(ROOT / "scripts/run/stable-endpoint.slurm")
    generations = ",".join(map(str, sorted(cohorts)))
    slots = sorted({VARIANTS.index(v) * 20 + int(seed) - 1
                    for jobs in cohorts.values() for v, meta in jobs.items()
                    for seed in meta["seeds"]})
    array = ",".join(map(str, slots))
    response = subprocess.check_output(
        ["sbatch", "--parsable", f"--array={array}%16", script, str(out), "trajectory", generations],
        text=True)
    job = response.strip().split(";")[0]
    print(f"Submitted {len(slots)} seed tasks in array {job}", flush=True)
    subprocess.run(["sbatch", f"--dependency=afterok:{job}", "--kill-on-invalid-dep=yes",
                    "--cpus-per-task=1", "--time=01:00:00", script, str(out), "summarize",
                    generations], check=True)


def trajectory(out, generations, index):
    variant, seed = VARIANTS[index // 20], index % 20 + 1
    for generation in generations:
        folder = out / f"gen_{generation}"
        manifest = json.loads((folder / PLAN).read_text())
        if str(seed) in manifest["cohorts"].get(variant, {}).get("seeds", {}):
            print(f"{variant} seed {seed}, generation {generation}", flush=True)
            task(folder, variant, seed)


def result_dir(out, variant, seed):
    return out / variant / f"seed_{seed}"


def task(out, variant, seed):
    manifest = json.loads((out / PLAN).read_text())
    meta = manifest["cohorts"][variant]
    streaming = manifest.get("stream_edits", False)
    worker = ROOT / "build" / ("stable-summary" if streaming else "stable-endpoint") / "neutrality_worker"
    cp, cfg = checkpoint(variant, seed, manifest["generation"]), config(variant)
    if (digest(worker), digest(cp), digest(cfg)) != (manifest["worker"], meta["seeds"][str(seed)], meta["config"]):
        raise ValueError("Worker or inputs differ from manifest")
    dest = result_dir(out, variant, seed)
    dest.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(dest / "neutrality.sqlite", timeout=120)) as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS parents (parent INTEGER PRIMARY KEY, summary TEXT NOT NULL)")
        saved = {row[0] for row in conn.execute("SELECT parent FROM parents")}
        def one(parent):
            final = dest / f"parent_{parent:04}.csv.gz"
            rates = dest / f"parent_{parent:04}.rates.csv.gz"
            if final.exists() and rates.exists():
                summary = parent_summary(final, rates, gzip.open, manifest)
            elif streaming:
                summary = stream_parent(worker, cfg, cp, seed, manifest["generation"], parent,
                                        manifest["edits_per_operator"])
            else:
                # Already queued jobs can still use their original, hash-checked worker.
                with tempfile.TemporaryDirectory(dir=os.environ.get("SLURM_TMPDIR")) as tmp:
                    raw = Path(tmp) / "results.csv"
                    subprocess.run([worker, "stable-endpoint", cfg, cp, str(seed), "1", raw,
                                    str(manifest["edits_per_operator"]), str(parent), str(manifest["generation"])], check=True)
                    summary = parent_summary(raw, Path(str(raw) + ".rates"), open, manifest)
            return parent, json.dumps(summary)
        pending = [parent for parent in range(1000) if parent not in saved]
        with ThreadPoolExecutor(int(os.environ.get("SLURM_CPUS_PER_TASK", 1))) as pool:
            for start in range(0, len(pending), BLOCK):
                results = list(pool.map(one, pending[start:start + BLOCK]))
                with conn:
                    conn.executemany("INSERT OR IGNORE INTO parents VALUES (?, ?)", results)


def parent_summary(path, rates_path, opener, manifest):
    if rates_path.exists():
        with opener(rates_path, "rt") as stream:
            parent_rates = next(csv.DictReader(stream))
    else:
        parent_rates = {}
    with opener(path, "rt") as stream:
        return summarize_edits(csv.DictReader(stream), parent_rates, manifest, path)


def summarize_edits(rows, parent_rates, manifest, source):
    by_op = defaultdict(list)
    for row in rows:
        if not parent_rates:
            matches, behavior = int(row["matching_episodes"]), int(row["behavior_id"])
            if (row["operator"] not in {"swap", "delete", "insert", "point"}
                    or not 0 <= float(row["parent_rate"]) <= 1 or not 0 <= matches <= 20
                    or behavior < 0 or (behavior == 0) != (matches == 20)):
                raise ValueError(f"Invalid neutrality edit in {source}")
        by_op[row["operator"]].append(row)
    compact = "parent_checkpoint_point" in parent_rates
    parent_ids = ({parent_rates["program"]} if compact else
                  {r["program"] for group in by_op.values() for r in group})
    if (len(parent_ids) != 1 or len(by_op["point"]) != manifest["edits_per_operator"]
            or any(len(group) > manifest["edits_per_operator"] for group in by_op.values())):
        raise ValueError(f"Invalid parent data: {source}")
    metrics = {}
    for op, group in by_op.items():
        n = len(group)
        delta = [float(r["delta_fitness"]) for r in group]
        if not all(map(math.isfinite, delta)):
            raise ValueError(f"Nonfinite fitness in {source}")
        behaviors = {int(r["behavior_id"]) for r in group}
        metrics[op] = [n, mean(delta), sum(x>0 for x in delta)/n,
            sum(x==0 for x in delta)/n, sum(x<0 for x in delta)/n,
            sum(int(r["matching_episodes"])==20 for r in group)/n,
            float(parent_rates[f"parent_checkpoint_{op}"] if compact else group[0]["parent_rate"]),
            len(behaviors), len(behaviors - {0})]
    return parent_ids.pop(), metrics


def summarize(out):
    manifest = json.loads((out / PLAN).read_text())
    cohorts = manifest["cohorts"]
    rows = []
    for variant, meta in cohorts.items():
        for seed in meta["seeds"]:
            operators = defaultdict(list)
            ids = set()
            db = result_dir(out, variant, seed) / "neutrality.sqlite"
            saved = {}
            if db.exists():
                with closing(sqlite3.connect(db)) as conn:
                    saved = dict(conn.execute("SELECT parent, summary FROM parents"))
            for parent in range(1000):
                path = result_dir(out, variant, seed) / f"parent_{parent:04}.csv.gz"
                if parent in saved:
                    program, metrics = json.loads(saved[parent])
                else:
                    program, metrics = parent_summary(path, path.with_name(f"parent_{parent:04}.rates.csv.gz"), gzip.open, manifest)
                if program in ids:
                    raise ValueError(f"Duplicate parent program: {program}")
                ids.add(program)
                for op, values in metrics.items():
                    operators[op].append(values)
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


def preflight(out, selected=None, edits=EDITS, launch=False):
    cohorts = plan(selected, out / "checkpoint_inventory.csv")
    worker = build(stable=True)
    fingerprint = digest(worker)
    smoke_tests(cohorts, worker)
    if digest(worker) != fingerprint:
        raise ValueError("Worker changed during smoke tests")
    if not launch:
        return
    # Check every existing manifest before submitting even the first array.
    for generation, jobs in cohorts.items():
        manifest = {"stream_edits": True, "generation": generation, "edits_per_operator": edits,
                    "worker": fingerprint, "cohorts": jobs}
        prepare(out / f"gen_{generation}", manifest)
    submit(out, cohorts)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["plan","smoke","submit","trajectory","summarize"])
    p.add_argument("--out", type=Path, default=ROOT / "experiments/stable_endpoint")
    p.add_argument("--generation", type=int, action="append", help="Limit plan/submit to this generation (repeatable)")
    p.add_argument("--edits-per-operator", type=int, default=EDITS, help="Independent edits per parent per eligible operator for submit (default: 50)")
    p.add_argument("--generations", type=lambda value: list(map(int, value.split(","))))
    p.add_argument("--index", type=int)
    args = p.parse_args()
    if args.edits_per_operator < 1:
        p.error("--edits-per-operator must be positive")
    os.environ["TPG"] = str(ROOT)
    out = args.out.resolve()
    if args.command == "plan": plan(args.generation)
    elif args.command in ("smoke", "submit"):
        preflight(out, args.generation, args.edits_per_operator, launch=args.command == "submit")
    elif args.command == "trajectory":
        trajectory(out, args.generations, args.index)
    elif args.generations:
        for generation in args.generations:
            summarize(out / f"gen_{generation}")
    else:
        summarize(out)
