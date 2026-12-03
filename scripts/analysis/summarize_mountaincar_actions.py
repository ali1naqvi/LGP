"""Summarize matched action trajectories, giving each training seed equal weight."""
import csv
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

folder = Path(sys.argv[1])
by_operator = defaultdict(list)
rows = []
for seed in range(1, 21):
    groups = defaultdict(list)
    with (folder / f"seed_{seed}.csv").open() as stream:
        for row in csv.DictReader(stream):
            assert int(row["seed"]) == seed and int(row["total_episodes"]) == 20
            groups[row["operator"]].append(row)
    assert set(groups) == {"swap", "delete", "insert", "point"}
    if folder.name.startswith("parents_"):
        assert len(groups["point"]) == int(folder.name.removeprefix("parents_"))
    for op, group in groups.items():
        assert len({r["program"] for r in group}) == len(group)
        assert all(0 <= int(r["matching_episodes"]) <= 20 for r in group)
        neutral = sum(int(r["matching_episodes"]) == 20 for r in group)
        freq = neutral / len(group)
        by_operator[op].append(freq)
        rows.append((seed, op, len(group), neutral, freq, mean(float(r["parent_rate"]) for r in group)))
with (folder / "summary_by_seed.csv").open("w") as stream:
    writer = csv.writer(stream)
    writer.writerow(("seed", "operator", "eligible", "neutral", "fraction", "mean_parent_rate"))
    writer.writerows(rows)
for op, values in by_operator.items():
    print(op, sum(r[2] for r in rows if r[1] == op), mean(values), stdev(values))
