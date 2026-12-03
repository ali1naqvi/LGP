"""Paired Pendulum fitness and action neutrality on 20 shared episode seeds."""
import argparse
import csv
import math
import subprocess
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from statistics import mean

from run_neutrality_pilot import ROOT, WORKER, build

VARIANT = "pendulum_execution_modified_rates"
FIELDS = ["operator", "offspring", "delta_fitness", "improved", "unchanged_fitness", "worsened", "action_neutral"]


def summarize(path, parents):
    totals = defaultdict(Counter)
    draws = Counter()
    with path.open() as stream:
        for row in csv.DictReader(stream):
            op = row["operator"]
            key = row["program"], op
            draws[key] += 1
            assert int(row["draw"]) == draws[key]
            delta = float(row["delta_fitness"])
            assert math.isfinite(delta)
            neutral = int(row["matching_episodes"]) == int(row["total_episodes"]) == 20
            assert not neutral or delta == 0
            totals[op].update(offspring=1, delta_fitness=delta, improved=int(delta > 0),
                              unchanged_fitness=int(delta == 0), worsened=int(delta < 0),
                              action_neutral=int(neutral))
    assert set(draws.values()) == {50} and sum(op == "point" for _, op in draws) == parents
    return [[op, t["offspring"], *(t[k] / t["offspring"] for k in FIELDS[2:])] for op, t in totals.items()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parents", type=int, default=1000)
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    build()
    out = ROOT / "experiments/pendulum_fitness_neutrality" / f"parents_{args.parents}_offspring_50"
    out.mkdir(parents=True, exist_ok=True)

    def run(seed):
        dest = out / f"seed_{seed}.csv"
        if not dest.exists():
            tmp = dest.with_suffix(".tmp")
            cp = ROOT / "experiments" / VARIANT / "checkpoints" / f"cp.5000.{seed}.0.rslt"
            subprocess.run([WORKER, "pendulum-fitness", ROOT / "configs" / (VARIANT + ".yaml"),
                            cp, str(seed), str(args.parents), tmp, "50"], check=True)
            rows = summarize(tmp, args.parents)
            tmp.replace(dest)
        else:
            rows = summarize(dest, args.parents)
        return [(seed, *row) for row in rows]

    with ThreadPoolExecutor(args.jobs) as pool:
        rows = [row for group in pool.map(run, range(1, 21)) for row in group]
    with (out / "summary_by_seed.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(["seed", *FIELDS])
        writer.writerows(rows)
    with (out / "summary.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(FIELDS)
        for op in ("delete", "insert", "point", "swap"):
            group = [r for r in rows if r[1] == op]
            writer.writerow([op, sum(r[2] for r in group),
                             *(mean(r[j] for r in group) for j in range(3, len(group[0])))])


if __name__ == "__main__":
    main()
