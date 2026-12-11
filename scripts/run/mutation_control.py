"""One verified classic-control rerun. Invoked from a frozen Slurm batch directory."""
import csv
from pathlib import Path
import re
import subprocess
import sys

ENVIRONMENTS = ("acrobot", "pendulum", "mountaincar_continuous")
SETTINGS = {
    "rotation_1": ("self_modifying_register_rotation", 1),
    "rotation_2": ("self_modifying_register_rotation", 2),
    "rotation_3": ("self_modifying_register_rotation", 3),
    "randomized_per_individual": ("randomize_self_modifying_register_order", 1),
    "initial_random": ("randomize_self_modifying_constants", 1),
}
PER_SEED = len(ENVIRONMENTS) * len(SETTINGS)


def assignment(stage, index):
    if stage not in ("smoke", "full") or not 1 <= index <= (1 if stage == "smoke" else 20) * PER_SEED:
        raise ValueError("Invalid verification stage or array index")
    seed, slot = divmod(index - 1, PER_SEED)
    env, variant = divmod(slot, len(SETTINGS))
    return ENVIRONMENTS[env], list(SETTINGS)[variant], seed + 1


def config(base, variant, seed, generations):
    for name, value in (("seed_tpg", seed), ("n_generations", generations)):
        base, count = re.subn(rf"(?m)^  {name}:.*$", f"  {name}: {value}", base)
        if count != 1:
            raise ValueError(f"Expected exactly one {name} setting")
    key, value = SETTINGS[variant]
    if re.search(rf"(?m)^\s*{key}:", base):
        raise ValueError(f"Duplicate {key} setting")
    return base + f"\nmutation_control:\n  {key}: {value}\n"


def verify(run, variant, seed, generations):
    prefix = f"VERIFIED_MUTATION {variant} seed={seed} founders=1000 "
    with (run / "logs/train.std").open() as stream:
        marker = next((line.strip() for line in stream if line.startswith(prefix)), None)
    orders = {"rotation_1": "5234", "rotation_2": "4523", "rotation_3": "3452",
              "initial_random": "2345", "randomized_per_individual": "2345"}
    count = 24 if variant == "randomized_per_individual" else 1
    if not marker or not marker.startswith(prefix + f"orders={count} first_order={orders[variant]} "):
        raise ValueError("Missing or incorrect runtime founder verification")
    with (run / f"logs/selection/selection.{seed}.0.csv").open() as stream:
        rows = csv.DictReader(stream)
        for index in range(generations + 1):
            row = next(rows, None)
            if row is None or int(row["generation"]) != index:
                raise ValueError(f"Missing generation {index}")
            if index == 0:
                for op in ("swap", "delete", "add", "mutate", "decoy"):
                    rate = float(row[f"elite_avg_start_rate_{op}"])
                    if not (0.26894 <= rate <= 0.73106 if variant == "initial_random" else rate == 0.1):
                        raise ValueError(f"Unexpected initial {op} rate {rate}")
    cp = run / f"checkpoints/cp.{generations}.{seed}.0.rslt"
    with cp.open() as stream:
        programs = 0
        for line in stream:
            if line.startswith("RegisterMachine:"):
                programs += 1
                order = re.search(r":RO([2-5]{4})(?=:|$)", line)
                if variant == "randomized_per_individual":
                    if not order or sorted(order[1]) != list("2345"):
                        raise ValueError("Missing or invalid inherited order in checkpoint")
                elif order:
                    raise ValueError("Unexpected per-program permutation")
        if not programs:
            raise ValueError("No checkpoint programs")
    return marker


def main(root, stage, index):
    env, variant, seed = assignment(stage, index)
    if stage == "full":
        for slot in range(1, PER_SEED + 1):
            if not (root / "smoke" / f"passed-{slot}").is_file():
                raise RuntimeError(f"Verification {slot} has not passed")
    family = "classic_control_evolved_constants" if variant == "initial_random" else "changed_mutation_order"
    run = root / stage / family / env / variant / f"seed_{seed}"
    run.mkdir(parents=True, exist_ok=False)
    (run / "logs").mkdir()
    (run / "checkpoints").mkdir()
    generations = 2 if stage == "smoke" else 5000
    base = (root / f"{env}_execution_modified_rates.yaml").read_text()
    params = run / "parameters.yaml"
    params.write_text(config(base, variant, seed, generations))
    command = ["srun", "--kill-on-bad-exit=1", str(root / "TPGExperimentMPI"),
               f"parameters_file={params}", f"seed_tpg={seed}", f"verify_mutation_condition={variant}"]
    with (run / "logs/train.std").open("w") as stdout, (run / "logs/train.err").open("w") as stderr:
        subprocess.run(command, cwd=run, stdout=stdout, stderr=stderr, check=True)
    marker = verify(run, variant, seed, generations)
    print(env, marker, f"generation={generations}")
    if stage == "smoke":
        (root / "smoke" / f"passed-{index}").write_text(f"{env} {marker}\n")


if __name__ == "__main__":
    main(Path.cwd(), sys.argv[1], int(sys.argv[2]))
