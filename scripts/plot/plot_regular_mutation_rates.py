"""Compare elite mutation rates in the four regular training environments."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from plot_elite_mutation_rates_all_environments_overlay import RATES, read_run
from plot_mutation_validation_comparison import COLORS, ROOT
from plot_training_requested_ranges import PANELS

VARIANTS = ("Runtime-modified", "Gene-encoded", "Static")


def load_complete(experiment, generations):
    folder = ROOT / "experiments" / experiment / "logs/selection"
    runs = []
    for path in sorted(folder.glob("selection.*.0.csv")):
        run = read_run(path)
        if run is not None:
            runs.append([[run[g][rate] for rate, _ in RATES[:4]] for g in generations])
    if not runs:
        raise ValueError(f"No complete runs for {experiment}")
    print(f"{experiment}: {len(runs)} complete seeds", flush=True)
    return np.asarray(runs)


def main():
    fig, axes = plt.subplots(len(PANELS), 4, sharex=True, sharey=True,
                             figsize=(10, 7), layout="constrained")
    combined, combined_axes = plt.subplots(len(PANELS), 1, sharex=True, sharey=True,
                                           figsize=(5.2, 7.4), layout="constrained")
    for col, (_, title) in enumerate(RATES[:4]):
        axes[0, col].set_title(title, fontsize=10)
    for row, (environment, endpoint, experiments) in enumerate(PANELS):
        generations = np.arange(endpoint + 1)
        axes[row, 0].set_ylabel(environment.replace(" Continuous", ""))
        combined_ax = combined_axes[row]
        combined_ax.set_title(environment, loc="left", fontsize=10)
        combined_ax.set_xlim(0, endpoint)
        combined_ax.grid(axis="y", alpha=.2)
        combined_ax.spines[["top", "right"]].set_visible(False)
        combined_ax.axhline(.1, color=COLORS[2], lw=1.3, label=VARIANTS[2])
        for experiment, color, label in zip(experiments[:2], COLORS, VARIANTS):
            runs = load_complete(experiment, generations)
            low, median, high = np.quantile(runs, [.25, .5, .75], axis=0)
            for col, ax in enumerate(axes[row]):
                ax.fill_between(generations, low[:, col], high[:, col], color=color,
                                alpha=.14, linewidth=0)
                ax.plot(generations, median[:, col], color=color, lw=1.2, label=label)
            mean_low, mean_median, mean_high = np.quantile(runs.mean(axis=2), [.25, .5, .75], axis=0)
            combined_ax.fill_between(generations, mean_low, mean_high, color=color,
                                     alpha=.14, linewidth=0)
            combined_ax.plot(generations, mean_median, color=color, lw=1.3, label=label)
        for ax in axes[row]:
            # All four standalone static configurations set these rates to 0.1.
            ax.axhline(.1, color=COLORS[2], lw=1.3, label=VARIANTS[2])
            ax.set(xlim=(0, endpoint), ylim=(0, 1), yticks=[0, .5, 1])
            ax.grid(axis="y", alpha=.2)
            ax.spines[["top", "right"]].set_visible(False)
    fig.supxlabel("Generation")
    fig.supylabel("Proportion")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center",
               ncols=3, frameon=False)
    combined_axes[-1].set_ylim(bottom=0)
    combined_axes[-1].set_xlabel("Generation")
    combined.supylabel("Mean mutation proportion across operators")
    handles, labels = combined_axes[0].get_legend_handles_labels()
    handles_by_label = dict(zip(labels, handles))
    combined.legend([handles_by_label[label] for label in VARIANTS], VARIANTS,
                    loc="outside lower center", ncols=3, frameon=True,
                    edgecolor=".8", fancybox=False, fontsize=9)
    output = ROOT / "output/mutation_investigation"
    output.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(output / f"regular_mutation_rate_comparison.{ext}", dpi=220)
        combined.savefig(output / f"regular_mean_mutation_rates.{ext}", dpi=220)


if __name__ == "__main__":
    main()
