"""Plot inherited S2–S6 for the training champion at each recorded generation."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

LABELS = ("S2 · Swap", "S3 · Delete", "S4 · Add", "S5 · Mutate", "S6 · Decoy")
COLUMNS = tuple(f"best_agent_mean_constant_s{reg}" for reg in range(2, 7))
COLORS = ("#4361a0", "#258077", "#b76b27", "#a3446a", "#403657")


def checkpoint_constants(path, team_id):
    memories = {}
    members = None
    line = ""
    with path.open() as checkpoint:
        for line in checkpoint:
            fields = line.rstrip().split(":")
            if fields[0] == "MemoryEigen" and fields[2] == "0" and int(fields[3]) >= 7:
                memories[int(fields[1])] = [float(value) for value in fields[7:12]]
            elif fields[0] == "team" and int(fields[1]) == team_id:
                members = [int(value) for value in fields[7:]]
    if line.strip() != "end" or not members or any(member not in memories for member in members):
        raise ValueError(f"Incomplete checkpoint data for team {team_id} in {path}")
    return np.mean([memories[member] for member in members], axis=0)


def load_best_run(experiment):
    def rank(row, path):
        return int(row["generation"]), float(row["best_fitness"]), -int(path.name.split(".")[1])

    # Compare fitness only after matching the latest generation.
    best = None
    for selection in sorted(experiment.rglob("logs/selection/selection.*.csv")):
        with selection.open() as handle:
            final = max(csv.DictReader(handle), key=lambda row: int(row["generation"]), default=None)
        if final is not None and (best is None or rank(final, selection) > rank(*best)):
            best = final, selection
    if best is None:
        raise ValueError(f"No selection rows found in {experiment}")

    final, selection = best
    endpoint = int(final["generation"])
    with selection.open() as handle:
        rows = sorted(csv.DictReader(handle), key=lambda row: int(row["generation"]))
    seed = int(selection.name.split(".")[1])
    checkpoint_dir = selection.parents[2] / "checkpoints"
    points = []
    for row in rows:
        generation = int(row["generation"])
        team_id = int(row["team_id"])
        values = [float(row.get(column) or "nan") for column in COLUMNS]
        if not np.isfinite(values).all():
            path = checkpoint_dir / f"cp.{generation}.{seed}.0.rslt"
            if not path.is_file():
                continue
            values = checkpoint_constants(path, team_id)
        points.append((generation, team_id, float(row["best_fitness"]), *values))
    if not points:
        raise ValueError(f"No champion constants saved for seed {seed} in {experiment}")
    return seed, endpoint, int(final["team_id"]), float(final["best_fitness"]), points


def plot(experiments, output):
    runs = [load_best_run(experiment) for experiment in experiments]
    fig, axes = plt.subplots(len(runs), 1, figsize=(9, 1.9 + 2.3 * len(runs)),
                             squeeze=False, layout="constrained")
    endpoints_only = all(len(run[-1]) == 1 for run in runs)
    title = "Inherited register constants of the training champion"
    if endpoints_only and len({run[-1][0][0] for run in runs}) == 1:
        title += f" · Generation {runs[0][-1][0][0]:,}"
    fig.suptitle(title, fontsize=15, fontweight="bold")
    for experiment, ax, run in zip(experiments, axes[:, 0], runs):
        seed, endpoint, team_id, fitness, points = run
        name = experiment.name.removesuffix("_execution_modified_rates").replace("_", " ").title()
        ax.set_title(f"{name}  |  Seed {seed}  |  Final team {team_id}  |  Fitness {fitness:g}",
                     loc="left", fontsize=11)
        generations, _, _, *values = zip(*points)
        for index, (label, color, series) in enumerate(zip(LABELS, COLORS, values)):
            if endpoints_only:
                ax.scatter(index, series[0], color=color, s=46)
                ax.annotate(f"{series[0]:.3g}", (index, series[0]), xytext=(8, 0),
                            textcoords="offset points", va="center", color=color)
            elif len(points) == 1:
                ax.scatter(generations[0], series[0], color=color, label=label, s=46)
            else:
                # Missing generations interrupt the line so checkpoint gaps stay visible.
                x = np.arange(generations[0], generations[-1] + 1)
                y = np.full(len(x), np.nan)
                y[np.asarray(generations) - x[0]] = series
                ax.plot(x, y, ".-", color=color, markersize=2, linewidth=1, label=label)
        ax.set_ylabel("Raw constant")
        if endpoints_only:
            ax.set(xlim=(-0.45, 4.6), xticks=range(5), xticklabels=LABELS)
            ax.margins(y=0.18)
        else:
            ax.set_xlim(0, max(1, endpoint * 1.02))
        ax.grid(alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    if not endpoints_only:
        axes[0, 0].legend(ncols=5, loc="lower left", bbox_to_anchor=(0, 1.16), frameon=False)
        axes[-1, 0].set_xlabel("Generation")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output.with_suffix(".png"), dpi=180)
    fig.savefig(output.with_suffix(".pdf"))
    plt.close(fig)

    with output.with_suffix(".csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("experiment", "seed", "generation", "team_id", "fitness", *COLUMNS))
        for experiment, (seed, _, _, _, points) in zip(experiments, runs):
            writer.writerows((experiment.name, seed, *point) for point in points)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiments", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True, help="Output basename")
    args = parser.parse_args()
    plot(args.experiments, args.output)
