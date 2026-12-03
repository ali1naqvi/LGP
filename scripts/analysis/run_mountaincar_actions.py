"""Sample isolated edits and compare actions across shared MountainCar episodes 1–20."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import subprocess

from run_neutrality_pilot import ROOT, WORKER, build

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parents", type=int, default=1000)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--offspring", type=int, default=1)
    args = parser.parse_args()
    build()
    variant = "mountaincar_continuous_execution_modified_rates"
    out = ROOT / "experiments/mountaincar_action_neutrality" / f"parents_{args.parents}"
    if args.offspring > 1:
        out = out / f"offspring_{args.offspring}"
    out.mkdir(parents=True, exist_ok=True)

    def run(seed):
        checkpoint = ROOT / "experiments" / variant / "checkpoints" / f"cp.5000.{seed}.0.rslt"
        dest = out / f"seed_{seed}.csv"
        tmp = dest.with_suffix(".tmp")
        subprocess.run([WORKER, "mountaincar-actions", ROOT / "configs" / (variant + ".yaml"),
                        checkpoint, str(seed), str(args.parents), tmp, str(args.offspring)], check=True)
        tmp.replace(dest)

    with ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(run, range(1, 21)))
