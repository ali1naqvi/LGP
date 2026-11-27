"""Compare all three mutation-rate variants for each directed transfer."""

import csv
from itertools import permutations

from plot_transfer_mutation_rates import ROOT, RATES, TASKS, TRANSFER_GENERATION, plt, np

INPUT = ROOT / "experiments/output/transfer_mutation_rates"
OUTPUT = INPUT / "by_transfer"
VARIANTS = (
    ("fixed_rates", "Fixed rates", "#555555", "--"),
    ("fixed_individual", "Inherited rates", "#2563a6", "-"),
    ("execution_modified_rates", "Execution-modified rates", "#b64d16", "-"),
)
LABELS = {task: label for task, label, _, _ in TASKS}


def read_variant(source, target, variant):
    directory = INPUT / source / variant
    filename = "elite_mutation_rates_by_seed.csv"
    for path in (directory / filename, directory / f"to_{target}" / filename):
        if not path.is_file():
            continue
        phases = {source: {}, target: {}}
        with path.open(newline="") as handle:
            for row in csv.DictReader(handle):
                task = row["task"]
                if task in phases:
                    generation = int(row["generation"])
                    phases[task].setdefault(generation, []).append(row)

        if (all(phases.values())
                and max(phases[source]) == TRANSFER_GENERATION
                and min(phases[target]) == TRANSFER_GENERATION + 1):
            return phases[source], phases[target]

    raise ValueError(f"No generation-{TRANSFER_GENERATION} data for {source} to {target} ({variant})")


def plot_phase(ax, phase, key, color, style, label=None):
    generations = sorted(phase)
    q1, median, q3 = np.asarray([
        np.quantile([float(row[key]) for row in phase[generation]], [.25, .5, .75])
        for generation in generations
    ]).T
    ax.plot(generations, median, color=color, linestyle=style, linewidth=1.4, label=label)
    ax.fill_between(generations, q1, q3, color=color, alpha=.09, linewidth=0)


def plot_transfer(source, target):
    fig, axes = plt.subplots(6, 1, figsize=(10, 11), sharex=True, layout="constrained")
    for variant, label, color, style in VARIANTS:
        for index, phase in enumerate(read_variant(source, target, variant)):
            plot_phase(axes[0], phase, "normalized_score", color, style, label if index == 0 else None)
            for ax, rate in zip(axes[1:], RATES):
                if variant == "execution_modified_rates":
                    plot_phase(ax, phase, f"output_{rate}", color, style)
                    plot_phase(ax, phase, f"start_{rate}", color, ":")
                elif rate != "decoy":
                    plot_phase(ax, phase, f"start_{rate}", color, style)

    axes[0].set_ylabel("Normalized score")
    axes[0].axhline(1, color=".65", linestyle=":", linewidth=.8)
    axes[0].legend(loc="best", ncol=3, fontsize=9)
    axes[1].plot([], [], color=VARIANTS[-1][2], linestyle=":", label="Execution-modified rates before execution")
    axes[1].legend(loc="best", fontsize=9)
    for ax, rate in zip(axes[1:], RATES):
        ax.set_ylabel(f"{rate.capitalize()} rate")
        ax.set_ylim(0, 1)
    for ax in axes:
        ax.axvline(TRANSFER_GENERATION + .5, color=".4", linewidth=1)
        ax.grid(alpha=.2)
    axes[-1].set_xlabel(f"Generation (transfer after {TRANSFER_GENERATION:,})")
    fig.suptitle(
        f"{LABELS[source]} → {LABELS[target]}\nMedian and interquartile range across available seeds"
    )
    for extension in ("png", "pdf"):
        fig.savefig(OUTPUT / f"{source}_to_{target}.{extension}", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for source, target in permutations(LABELS, 2):
        plot_transfer(source, target)
