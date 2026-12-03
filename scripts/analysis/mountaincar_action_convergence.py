"""Summarize the 50-draw assay at nested sample sizes, by training seed."""
import csv
import sys
from collections import Counter
from pathlib import Path

folder = Path(sys.argv[1])
rows = []
for seed in range(1, 21):
    counts = Counter()
    neutral = Counter()
    per_parent = Counter()
    with (folder / f"seed_{seed}.csv").open() as stream:
        for row in csv.DictReader(stream):
            operator = row["operator"]
            draw = int(row["draw"])
            parent = row["program"], operator
            per_parent[parent] += 1
            assert draw == per_parent[parent] and int(row["seed"]) == seed
            assert int(row["total_episodes"]) == 20
            for limit in (10, 25, 50):
                if draw <= limit:
                    key = (operator, limit)
                    counts[key] += 1
                    neutral[key] += int(row["matching_episodes"]) == 20
    assert per_parent and set(per_parent.values()) == {50}
    assert sum(op == "point" for _, op in per_parent) == 1000
    for (operator, limit), total in sorted(counts.items()):
        hits = neutral[operator, limit]
        rows.append((seed, operator, limit, total, hits, hits / total))
with (folder / "convergence_by_seed.csv").open("w") as stream:
    writer = csv.writer(stream)
    writer.writerow(("seed", "operator", "offspring_per_parent", "mutants", "neutral", "fraction"))
    writer.writerows(rows)
