"""Compare best-individual effective instruction counts across environments."""

import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from plot_mutation_validation_comparison import COLORS, MAX_GENERATION, ROOT
from plot_training_requested_ranges import PANELS

VARIANTS = ("Runtime-modified", "Gene-encoded", "Static")


def summarize(experiment):
    folder = ROOT / "experiments" / experiment / "logs/selection"
    runs = []
    for path in sorted(folder.glob("selection.*.0.csv")):
        counts = {}
        with path.open(newline="") as handle:
            for row in csv.DictReader(handle):
                generation = int(row["generation"])
                if 0 <= generation <= MAX_GENERATION:
                    total = int(row["program_instruction_count"])
                    effective = int(row["effective_program_instruction_count"])
                    if generation in counts or not 0 <= effective <= total:
                        raise ValueError(f"Invalid instruction counts in {path} at generation {generation}")
                    counts[generation] = effective
        if len(counts) == MAX_GENERATION + 1:
            runs.append([counts[g] for g in range(MAX_GENERATION + 1)])
    if not runs:
        raise ValueError(f"No complete runs for {experiment}")
    print(experiment, len(runs), "complete runs", "endpoint medians", np.median(runs, axis=0)[-1])
    return np.quantile(runs, [.25, .5, .75], axis=0)


def main():
    generations = np.arange(MAX_GENERATION + 1)
    fig, axes = plt.subplots(len(PANELS), 1, sharex=True, sharey=True,
                             figsize=(5.2, 8.6), layout="constrained")
    for ax, (environment, _, experiments) in zip(axes, PANELS):
        for experiment, color in zip(experiments, COLORS):
            lower, median, upper = summarize(experiment)
            ax.fill_between(generations, lower, upper, color=color, alpha=.14, linewidth=0)
            ax.plot(generations, median, color=color, lw=1.3)
        ax.set_title(environment, loc="left", fontsize=11)
        ax.set(xlim=(0, MAX_GENERATION), ylim=(0, None))
        ax.grid(axis="y", alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[-1].set_xlabel("Generation")
    fig.supylabel("Effective instructions per best individual")
    variants = [Line2D([], [], color=color, label=label)
                for label, color in zip(VARIANTS, COLORS)]
    fig.legend(handles=variants, loc="outside lower center", ncols=3,
               frameon=False, fontsize=9)
    output = ROOT / "output/instruction_complexity"
    output.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(output / f"classic_control_instruction_complexity.{ext}", dpi=220)


if __name__ == "__main__":
    main()
