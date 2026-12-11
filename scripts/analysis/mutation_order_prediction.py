"""Exploratory prediction of elite output-rate order from default assignments.

Run from any directory. Rotation comparisons assume the recorded config was
active. Matching trajectories are a diagnostic for that assumption.
"""
from pathlib import Path
from itertools import combinations
import numpy as np

ROOT = Path(__file__).resolve().parents[2] / "experiments"
SEEDS = range(1, 21)
OPS = ("swap", "delete", "add", "mutate")
PAIRS = np.triu_indices(4, 1)
VARIANTS = ("rotation_1", "rotation_2", "rotation_3",
            "randomized_per_individual", "fresh_shuffle_per_offspring")


def read(folder, seed):
    path = folder / "logs/selection" / f"selection.{seed}.0.csv"
    with path.open("rb") as stream:
        header = next(stream).decode().strip().split(",")
        assert header[0] == "generation"
        assert header[17:21] == ["elite_avg_output_rate_" + op for op in OPS]
        rows = [line.split(b",", 22) for line in stream]
    if not rows or rows[-1][0] != b"5000":
        return None
    assert all(int(row[0]) == i for i, row in enumerate(rows)) and len(rows) == 5001
    return np.array([row[17:21] for row in rows], dtype=float)


def order(values):
    rates = values[-500:].mean(axis=0)
    assert np.isfinite(rates).all()
    return np.sign(np.subtract.outer(rates, rates)[PAIRS])


def accuracy(prediction, actual):
    # Tied predictions or outcomes get half credit.
    return 0.5 + 0.5 * np.mean(prediction * order(actual))


def report(label, scores):
    # Swap both scores as a block within each seed, conditional on predictions.
    a, b = np.array(scores).T
    differences = a - b
    null = np.array([0.])
    for d in differences:
        null = np.concatenate((null + d, null - d))
    p = np.mean(abs(null) >= abs(differences.sum()) - 1e-10)
    print(f"{label} (n={len(a)}) {a.mean():.1%} vs {b.mean():.1%}, "
          f"difference {100 * differences.mean():+.1f} pp, nominal two-sided p={p:.4g}")


def analyze(env):
    base = {s: read(ROOT / f"{env}_execution_modified_rates", s) for s in SEEDS}
    rotations, controls = [], []
    matches = early = complete = 0
    for s in SEEDS:
        prediction = np.sign(sum(order(x) for seed, x in base.items()
                                 if seed != s and x is not None))
        runs = [read(ROOT / "changed_mutation_order" / env / v / f"seed_{s}", s)
                for v in VARIANTS]
        inherited, fresh = runs[-2:]
        if inherited is not None and fresh is not None:
            controls.append([accuracy(prediction, x) for x in (inherited, fresh)])
        for x, y in combinations(runs[:4], 2):
            if x is not None and y is not None:
                complete += 1
                early += np.array_equal(x[1], y[1])
                matches += np.array_equal(x, y)
        if all(x is not None for x in runs[:3]):
            # Operator i uses slot (i - rotation) mod 4. Undo the assignment
            # to compare physical S2-S5 order with the same baseline prediction.
            rotations.append(np.mean([
                [accuracy(prediction, x), accuracy(prediction, np.roll(x, -r, axis=1))]
                for r, x in enumerate(runs[:3], 1)], axis=0))
    print(env, "incomplete baseline seeds", [s for s in SEEDS if base[s] is None])
    print(f"Matching output vectors among rotations and inherited random: "
          f"generation 1 {early}/{complete}, whole trajectory {matches}/{complete}")
    report("Operator vs register", rotations)
    report("Inherited vs fresh (nominal operator labels)", controls)


if __name__ == "__main__":
    for environment in ("acrobot", "pendulum", "mountaincar_continuous"):
        analyze(environment)
