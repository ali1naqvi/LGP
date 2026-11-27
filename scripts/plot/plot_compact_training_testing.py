"""Combine the four-environment training summary and verified test replays."""
import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from test_training_5000 import METHODS, draw_test_boxes, load_test_scores, replay
from plot_training_requested_ranges import COLORS, OUTPUT, PANELS


def main():
    training = defaultdict(list)
    with (OUTPUT / "training_summary.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            training[row["environment"], row["experiment"]].append(row)

    manifest = replay.read_manifest(replay.RESULT_DIR / "manifest.csv")
    scores, outlier = load_test_scores(manifest)
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(2, 4, figsize=(7, 3.15), layout="constrained")
    fig.get_layout_engine().set(h_pad=.035, w_pad=.035)
    for i, (environment, endpoint, experiments) in enumerate(PANELS):
        train, test = axes[:, i]
        for experiment, color in zip(experiments, COLORS):
            rows = sorted(training[environment, experiment], key=lambda row: int(row["generation"]))
            generation, median, low, high = np.array([
                [float(row[key]) for key in ("generation", "median", "q25", "q75")]
                for row in rows
            ]).T
            train.plot(generation, median, color=color, lw=1)
            train.fill_between(generation, low, high, color=color, alpha=.14, linewidth=0)
        train.set_title(environment.replace(" Continuous", ""), fontsize=10, pad=4)
        train.set(xlim=(0, endpoint), xticks=[0, 2500, 5000], xticklabels=["0", "2.5k", "5k"])
        train.set_xlabel("Generation", fontsize=8, labelpad=1)
        draw_test_boxes(test, [scores[environment, method] for method in METHODS],
                        COLORS, outlier if i == 0 else None, median_width=1.3, flier_size=3)
        test.set_xticks([])
        test.grid(False, axis="x")
        for ax in (train, test):
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
            ax.tick_params(labelsize=8, pad=2)
            ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_ylabel("Training score", fontsize=9)
    axes[1, 0].set_ylabel("Test score", fontsize=9)
    fig.align_ylabels()
    labels = ("Runtime-modified", "Gene-encoded", "Static")
    fig.legend(handles=[Line2D([], [], color=color, lw=2, label=label)
                        for color, label in zip(COLORS, labels)],
               loc="outside lower center", ncols=3, frameon=False, fontsize=9)
    for ext in ("pdf", "png"):
        fig.savefig(OUTPUT / f"training_testing_compact.{ext}", dpi=300)


if __name__ == "__main__":
    main()
