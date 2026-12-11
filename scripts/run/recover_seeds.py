"""Plan audited seed gaps against remote results, or execute one Slurm array task."""
import fcntl
import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path.cwd()
EXP = ROOT / "experiments"
OUT = EXP / "seed_recovery"
BIN = ROOT / "build/release/experiments/TPGExperimentMPI"
sys.path[:0] = [str(ROOT / p) for p in ("scripts/run", "scripts", "scripts/analysis")]
from transfer_pendulum_to_acrobot import checkpoint_generation, run_stage
import replay_test_table as replay

R = "execution_modified_rates"
I = "fixed_individual"
A, P, M = "acrobot", "pendulum", "mountaincar_continuous"
ALL = tuple(range(1, 21))
FIRST_RECOVERY_SEED = 30
SPARE_COUNT = 3
groups = {}


def group(family, name, seeds):
    groups[name] = (family, tuple(seeds))


group("training", A + "_" + R, [18])
group("training", "pendulum_fixed_individual_all", [5, 7, 9, 10, 13, 15, 16, 20])
for method in (R, I, "fixed_rates"):
    for rep in ("matrix", "regular"):
        group("training", f"halfcheetah_{method}_{rep}", ALL)
for name, seed in (("halfcheetah_inherited_rates_vector", 8),
                   ("reacher_fixed_individual_vector", 17), ("reacher_inherited_rates_vector", 5)):
    group("training", name, [seed])
for prefix in ("acrobot_dynamic", "acrobot_dynamic_frozen"):
    group("dynamic", prefix + "/" + I, [1, 7, 12, 14])
for src, dst, method, seeds in (
    (A, M, R, [18, 20]), (A, M, I, [2, 5]), (A, P, R, [8, 10, 18]),
    (A, P, I, [5]), (P, A, R, [6, 7, 11]), (P, M, R, [3, 11, 15, 20]),
):
    group("transfer", f"{src}_to_{dst}_{method}", seeds)
for src in (A, P, M):
    for dst in (A, P, M):
        if src != dst:
            group("frozen-transfer", f"{src}_to_{dst}_{R}_frozen", ALL)
    group("mutation-order", f"changed_mutation_order/{src}/fresh_shuffle_per_offspring", ALL)
for rotation, seeds in ((1, [18]), (2, [12, 18])):
    group("mutation-order", f"changed_mutation_order/acrobot/rotation_{rotation}", seeds)
for env, cond, seeds in ((A, "0.2", [12, 16]), (A, "0.4", [18]), (A, "random", [18]),
                         (P, "0.2", [14]), (P, "0.4", [14, 16])):
    group("constants", f"classic_control_evolved_constants/{env}/initial_{cond}", seeds)
for name, seeds in ((A+"_"+R, [12, 18, 19]), (A+"_"+I, [1, 11]), (A+"_fixed_rates", [7]),
                    (M+"_"+I, [15]), (P+"_"+R, [12, 13]), (P+"_fixed_individual_all", [5, 7, 9, 10, 13, 15, 16, 20]),
                    (P+"_fixed_rates", [5]), ("reacher_fixed_individual_vector", [17])):
    group("test", "testing_5000/"+name, seeds)


def transfer_parts(name):
    src, rest = name.split("_to_")
    dst = next(e for e in (A, P, M) if rest.startswith(e+"_"))
    return src, dst, rest[len(dst)+1:]


def source(name):
    if "_to_" in name:
        src, _, method = transfer_parts(name)
        key = src + "_" + method.removesuffix("_frozen")
        return key + "_all" if key == "pendulum_fixed_individual" else key
    if name.startswith("acrobot_dynamic_frozen/"):
        return name.replace("_frozen/", "/")
    if name.startswith("testing_5000/"):
        return name.split("/")[1]
    return None


def runs(name, seed):
    suffix = Path(name) / f"seed_{seed}"
    if "_to_" in name:
        suffix /= transfer_parts(name)[1]
    yield OUT / suffix
    yield EXP / suffix
    if name.startswith("acrobot_dynamic/"):
        yield EXP / "acrobot_dynamic" / suffix
    if "/" not in name and "_to_" not in name:
        yield EXP / name


def checkpoint(directory, seed, generation):
    path = directory / "checkpoints" / f"cp.{generation}.{seed}.0.rslt"
    if path.is_file():
        try:
            if checkpoint_generation(path, seed) == generation:
                return path
        except (ValueError, OSError):
            pass
    return None


def logs(directory, seed, kind):
    return (directory/"logs"/kind).glob(f"{kind}.{seed}.*.csv")


def row_at(directory, seed, generation, kind):
    token = f"{generation},".encode()
    for path in logs(directory, seed, kind):
        if generation == 5001:  # first target generation can be far from EOF
            with path.open("rb") as stream:
                if any(line.startswith(token) for line in stream):
                    return True
        else:
            with path.open("rb") as stream:
                stream.seek(max(0, path.stat().st_size-32768))
                if stream.tell():
                    stream.readline()
                if any(line.startswith(token) for line in stream):
                    return True
    return False


def source_run(name, seed, selection=False):
    for directory in runs(name, seed):
        if checkpoint(directory, seed, 5000) and (not selection or row_at(directory, seed, 5000, "selection")):
            return directory
    return None


def complete(name, seed):
    if name.startswith("testing_5000/"):
        filename = f"{source(name)}.g5000.s{seed}.n20.json"
        for base in (ROOT/"output", EXP/"output", OUT):
            p = base/"testing_5000/jobs"/filename
            if p.is_file() and len(json.loads(p.read_text()).get("test_scores", [])) == 20:
                return True
        return False
    target = 10000 if "_to_" in name else 6000 if "dynamic_frozen" in name else 5000
    for d in runs(name, seed):
        if name == f"{P}_to_{A}_{R}" and not row_at(d, seed, 5001, "selection"):
            continue
        if checkpoint(d, seed, target) or any(row_at(d, seed, target, k) for k in ("selection", "timing", "replacement")):
            return True
    return False


def config(name):
    for base in (ROOT/"configs", ROOT/"configs/done"):
        path = base/(name+".yaml")
        if path.is_file():
            return path
    raise FileNotFoundError(name)


def train(name, seed, directory):
    cfg = name
    settings = {}
    if name.startswith("acrobot_dynamic"):
        cfg = "acrobot_dynamic_" + I
        if "_frozen/" in name:
            parent = source_run(source(name), seed)
            cfg_text = (parent/"parameters.yaml").read_text()
            cp = checkpoint(parent, seed, 5000)
            link = directory/"checkpoints"/cp.name
            if not link.exists():
                link.symlink_to(cp)
            settings["acrobot_mass_freeze_generation"] = 5000
    elif "/" in name:
        family, env, condition = name.split("/")
        cfg = env+"_"+R
        if condition.startswith("rotation_"):
            settings["self_modifying_register_rotation"] = int(condition[-1])
        elif condition.startswith("fresh_shuffle"):
            settings.update(randomize_self_modifying_register_order=1, shuffle_self_modifying_rates_per_offspring=1)
        elif condition == "initial_random":
            settings["randomize_self_modifying_constants"] = 1
        else:
            for op in ("swap", "delete", "add", "mutate"):
                settings["p_instructions_"+op] = condition.split("_")[1]
    if "_frozen/" not in name:
        cfg_text = config(cfg).read_text()
    for key, value in settings.items():
        pattern = rf"(?m)^(  {key}:).*$"
        if re.search(pattern, cfg_text):
            cfg_text = re.sub(pattern, rf"\g<1> {value}", cfg_text)
        else:
            cfg_text += f"\nrecovery_{key}:\n  {key}: {value}\n"
    last = 6000 if "_frozen/" in name else 5000
    run_stage(BIN, directory, cfg_text, seed, 42, last, int(os.environ["SLURM_NTASKS"]), "srun")


def run(name, seed, need_source, need_selection):
    if complete(name, seed) and (not need_source or source_run(name, seed, need_selection)):
        return
    parent = source(name)
    if parent:
        pdir = source_run(parent, seed, name.startswith("testing_5000/"))
        if not pdir:
            raise RuntimeError(f"Missing source {parent} seed {seed}")
        cp = checkpoint(pdir, seed, 5000)
    if "_to_" in name:
        src, dst, variant = transfer_parts(name)
        source_root = OUT/"transfer_sources"/name/f"seed_{seed}"
        cpdir = source_root/parent/"checkpoints"
        cpdir.mkdir(parents=True, exist_ok=True)
        link = cpdir/cp.name
        if not link.exists():
            link.symlink_to(cp)
        runner = f"transfer_{src.replace('mountaincar_continuous','mountaincar')}_to_{dst}.py"
        subprocess.run([sys.executable, str(ROOT/"scripts/run"/runner), variant, "--seed", str(seed),
                        "--launcher", "srun", "--processes", os.environ["SLURM_NTASKS"],
                        "--jobs", "1", "--generations", "10000", "--source-dir", str(source_root),
                        "--output-dir", str(OUT)], check=True)
    elif name.startswith("testing_5000/"):
        env = next(e for e in (A, P, M, "reacher") if parent.startswith(e))
        label = {M:"Mountain Car Continuous", A:"Acrobot", P:"Pendulum", "reacher":"Reacher"}[env]
        selection = None
        for path in logs(pdir, seed, "selection"):
            try:
                selection = replay.selected_agent(path, 5000)
                break
            except ValueError:
                continue
        team, fitness = selection
        method = "Modified mutation rates" if R in parent else "Fixed individual mutation rates" if I in parent else "Fixed mutation rates"
        row = dict(environment=label, method=method, experiment=parent, generation=5000, seed=seed,
                   team_id=team, training_fitness=fitness, checkpoint=str(cp.relative_to(ROOT)),
                   config=str(config(parent).relative_to(ROOT)), test_eval_parameter=("mj" if env=="reacher" else env)+"_n_eval_test")
        replay.RESULT_DIR = OUT/"testing_5000"
        replay.run_jobs([row], 20, run_directory=pdir)
    else:
        directory = next(runs(name, seed))
        directory.mkdir(parents=True, exist_ok=True)
        for sub in ("logs", "checkpoints"):
            (directory/sub).mkdir(exist_ok=True)
        train(name, seed, directory)
    if not complete(name, seed) or (need_source and not source_run(name, seed, need_selection)):
        raise RuntimeError(f"Endpoint verification failed for {name} seed {seed}")


def main():
    action, *args = sys.argv[1:]
    if action == "work":
        tasks = json.loads(Path(args[0]).read_text())
        task = tasks[int(os.environ["SLURM_ARRAY_TASK_ID"])]
        os.environ.update(TPG=str(ROOT), OMP_NUM_THREADS="1")
        name, seed, *_ = task
        lock_path = OUT/"jobs"/(name.replace("/", ".")+f".{seed}.lock")
        with lock_path.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            run(*task)
        return
    families = {family for family, _ in groups.values()}
    if action not in ("plan", "submit") or set(args)-families:
        raise SystemExit("Use plan or submit followed by optional families: "+", ".join(sorted(families)))
    phases = [{}, {}, {}]
    for name, (family, seeds) in groups.items():
        if args and family not in args:
            continue
        parent = source(name)
        deficit = sum(not complete(name, original) for original in seeds)
        if not deficit:
            continue
        for seed in range(FIRST_RECOVERY_SEED, FIRST_RECOVERY_SEED + deficit + SPARE_COUNT):
            if complete(name, seed):
                continue
            phase = 2 if family == "test" else int(bool(parent))
            phases[phase].setdefault((name, seed), [False, False])
            if parent and not source_run(parent, seed, family=="test"):
                req = phases[0].setdefault((parent, seed), [True, False])
                req[0] = True
                req[1] |= family=="test"
    from itertools import groupby
    from tempfile import NamedTemporaryFile
    previous = []
    for phase in phases:
        tasks = [[name, seed, *flags] for (name, seed), flags in sorted(phase.items())]
        for name, rows in groupby(tasks, key=lambda t:t[0]):
            print(name, " ".join(str(row[1]) for row in rows), flush=True)
        if action != "submit" or not tasks:
            continue
        if not os.access(BIN, os.X_OK):
            raise SystemExit(f"Missing executable: {BIN}")
        with NamedTemporaryFile(mode="w", dir=OUT/"jobs", suffix=".json", delete=False) as f:
            json.dump(tasks, f)
        command = ["sbatch", "--parsable", "--account=def-skelly", "--job-name=seed-recovery",
                   "--ntasks="+("1" if phase is phases[2] else "21"), "--mem-per-cpu=6G",
                   "--time=0-23:00:00", f"--array=0-{len(tasks)-1}%4", f"--output={OUT}/jobs/%A_%a.out"]
        if previous:
            command.append("--dependency=afterany:"+":".join(previous))
        worker = shlex.join([sys.executable, str(Path(__file__).resolve()), "work", f.name])
        job = subprocess.check_output([*command, "--wrap", worker], text=True).strip().split(";")[0]
        previous.append(job)
        print("Submitted", job, flush=True)


if __name__ == "__main__":
    main()
