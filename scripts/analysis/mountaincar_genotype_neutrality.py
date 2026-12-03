"""Exact unchanged-genome probability conditional on an eligible instruction edit."""
import csv
from collections import Counter
from math import comb
from pathlib import Path
from statistics import mean
import sys

root = Path(__file__).resolve().parents[2]
directory = root / "experiments/mountaincar_continuous_execution_modified_rates/checkpoints"
writer = csv.writer(sys.stdout)
writer.writerow(["seed", "programs", "swap_eligible", "insert_eligible", "delete", "swap", "insert", "point"])
for seed in range(1, 21):
    swaps, points = [], []
    insert_eligible = 0
    with (directory / f"cp.5000.{seed}.0.rslt").open() as checkpoint:
        for line in checkpoint:
            if not line.startswith("RegisterMachine:"):
                continue
            fields = line.rstrip().split(":")
            code = [s for s in fields[fields.index("SL4") + 1:] if s.endswith("_")]
            counts = Counter(code)
            n = len(code)
            if n > 1:
                swaps.append(sum(comb(k, 2) for k in counts.values()) / comb(n, 2))
            insert_eligible += n < 200
            # MutateInt forces a different value. CONST_SET restores source 1 to zero.
            points.append(sum(k for s, k in counts.items() if s.split("_")[3] == "55"
                              and s.startswith("0_")) / (8 * n) + (75 - 20) / (8 * 74 * 20))
    writer.writerow([seed, len(points), len(swaps), insert_eligible, 0, mean(swaps), 0, mean(points)])
