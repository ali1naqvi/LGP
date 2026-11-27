"""Plot the three mutation variants over the requested environment ranges."""

import csv
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from plot_mutation_validation_comparison import COLORS, EXPERIMENTS, LABELS, ROOT, load_experiment
from plot_test_boxplots import load_scores, METHODS


PANELS = (
    ("Mountain Car Continuous", 5000, EXPERIMENTS["Mountain Car Continuous"]),
    ("Pendulum", 5000, ("pendulum_execution_modified_rates", "pendulum_fixed_individual_all", "pendulum_fixed_rates")),
    ("Acrobot", 5000, ("acrobot_execution_modified_rates", "acrobot_fixed_individual", "acrobot_fixed_rates")),
    ("Reacher", 5000, ("reacher_execution_modified_rates_regular", "reacher_fixed_individual_regular", "reacher_fixed_rates_regular")),
)
# The existing test replays use one-point Pendulum and vector Reacher.
PANELS_WITH_TESTS = (
    PANELS[0],
    ("Pendulum", 5000, ("pendulum_execution_modified_rates", "pendulum_fixed_individual_one_point", "pendulum_fixed_rates")),
    PANELS[2],
    ("Reacher", 5000, ("reacher_execution_modified_rates_vector", "reacher_fixed_individual_vector", "reacher_fixed_rates_vector")),
    ("Half Cheetah", 5000, ("halfcheetah_execution_modified_rates_vector", "halfcheetah_fixed_individual_vector", "halfcheetah_fixed_rates_vector")),
)
OUTPUT = ROOT / "output" / "training_requested_ranges"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-tests", action="store_true")
    args = parser.parse_args()
    panels = PANELS_WITH_TESTS if args.with_tests else PANELS
    OUTPUT.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(2 if args.with_tests else 1, len(panels),
                             figsize=(18, 9.0 if args.with_tests else 5.1),
                             layout="constrained", squeeze=False)
    rows = []
    for panel_index, (ax, (environment, endpoint, experiments)) in enumerate(zip(axes[0], panels)):
        for name, label, color in zip(experiments, LABELS, COLORS):
            runs, total = load_experiment(name, "best_fitness")
            generations = sorted(g for g in set().union(*(run.keys() for run in runs)) if g <= endpoint)
            summaries = []
            for generation in generations:
                values = [run[generation] for run in runs if generation in run]
                q25, median, q75 = np.quantile(values, [.25, .5, .75])
                summaries.append((median, q25, q75))
                rows.append(dict(environment=environment, variant=label, experiment=name,
                                 generation=generation, n_runs=len(values), median=median, q25=q25, q75=q75))
            median, q25, q75 = np.array(summaries).T
            ax.plot(generations, median, color=color, linewidth=1.8, label=label)
            ax.fill_between(generations, q25, q75, color=color, alpha=.14)
            counts = [sum(g in run for run in runs) for g in generations]
            terminal = sum(endpoint in run for run in runs)
            print(f"{environment}: {label}: {total} logs; {min(counts)}–{max(counts)} contributing runs; {terminal} at generation {endpoint}")
        ax.set_xlim(0, endpoint)
        if not args.with_tests:
            ticks = range(0, endpoint + 1, 1000)
            ax.set_xticks(ticks, labels=["0" if tick == 0 else f"{tick // 1000}k" for tick in ticks])
        panel_environment = environment.replace("Mountain Car Continuous", "Mountain Car")
        ax.set_title(f"({chr(97 + panel_index)}) {panel_environment}",
                     fontsize=17 if args.with_tests else 23, pad=10)
        ax.set_xlabel("Generation", fontsize=15 if args.with_tests else 21, labelpad=7)
        if ax is axes[0, 0]:
            ax.set_ylabel("Score", fontsize=15 if args.with_tests else 21, labelpad=8)
        ax.tick_params(labelsize=13 if args.with_tests else 17, pad=5)
        ax.spines[["top", "right"]].set_visible(False)
    if args.with_tests:
        scores = load_scores()
        for panel_index, (ax, (environment, endpoint, _)) in enumerate(zip(axes[1], panels)):
            generation = None if environment == "Acrobot" else endpoint
            data = [scores[(environment, generation, label)] for label in LABELS]
            result = ax.boxplot(data, widths=.55, patch_artist=True, whis=1.5,
                                medianprops={"linewidth": 2.2},
                                flierprops={"marker": "o", "markersize": 5,
                                            "markerfacecolor": "none", "linestyle": "none"})
            for index, color in enumerate(COLORS):
                result["boxes"][index].set(facecolor=color, edgecolor=color, alpha=.26, linewidth=1.5)
                result["medians"][index].set(color=color)
                result["fliers"][index].set(markeredgecolor=color)
                for item in result["whiskers"][2*index:2*index+2] + result["caps"][2*index:2*index+2]:
                    item.set(color=color, linewidth=1.2)
            panel_environment = environment.replace("Mountain Car Continuous", "Mountain Car")
            title = f"({chr(97 + panel_index)}) Testing - {panel_environment}"
            ax.set(ylabel="Test fitness" if ax is axes[1, 0] else "",
                   xticks=(1, 2, 3), xticklabels=[short for _, short, _ in METHODS])
            ax.set_title(title, fontsize=17, pad=10)
            if ax is axes[1, 0]:
                ax.set_ylabel("Test fitness", fontsize=15, labelpad=8)
            ax.tick_params(axis="y", labelsize=13, pad=5)
            ax.tick_params(axis="x", labelsize=11, pad=6)
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(False, axis="x")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    if not args.with_tests:
        labels = ("Runtime-modified", "Gene-encoded", "Static")
        fig.get_layout_engine().set(h_pad=.12)
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False,
               fontsize=14 if args.with_tests else 19,
               title=("Training: median and 25th–75th percentile · Testing: 20 seed means per variant"
                      if args.with_tests else None),
               title_fontsize=13)
    stem = "training_and_testing" if args.with_tests else "training_curves"
    for extension in ("png", "pdf"):
        fig.savefig(OUTPUT / f"{stem}.{extension}", dpi=180, bbox_inches="tight")
    plt.close(fig)
    with (OUTPUT / "training_summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(OUTPUT / f"{stem}.png")


if __name__ == "__main__":
    main()
