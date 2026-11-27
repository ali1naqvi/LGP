"""Plot paired changes in elite output rates around task transfer."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "output/mutation_investigation"
VARIANT = "_execution_modified_rates"
NAMES = {"acrobot": "Acrobot", "mountaincar_continuous": "Mountain Car", "pendulum": "Pendulum"}


def main():
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 4, figsize=(9, 3.8), sharey=True, sharex=True,
                             layout="constrained")
    labels = []
    separators = []
    with np.load(OUTPUT / "trajectories.npz") as data:
        groups = sorted({key.split("|")[0] for key in data.files
                         if "_to_" in key and key.split("|")[0].endswith(VARIANT)})
        for index, group in enumerate(groups):
            source, target = group.removesuffix(VARIANT).split("_to_")
            if index and source != groups[index - 1].split("_to_")[0]:
                separators.append(index - .5)
            for variant, color, offset in ((VARIANT, "tab:green", -.15),
                                           ("_fixed_individual", "tab:blue", .15)):
                target_group = group.removesuffix(VARIANT) + variant
                suffix = "_one_point" if source == "pendulum" and variant == "_fixed_individual" else ""
                changes = []
                for key in data.files:
                    name, seed = key.split("|")
                    source_key = f"{source}{variant}{suffix}|{seed}"
                    if name != target_group or source_key not in data:
                        continue
                    before, after = data[source_key], data[key]
                    before = before[(before[:, 0] >= 4501) & (before[:, 0] <= 5000)]
                    after = after[(after[:, 0] >= 5001) & (after[:, 0] <= 5500)]
                    if len(before) != 500 or len(after) != 500:
                        continue
                    changes.append(100 * (np.median(after[:, 11:15], axis=0)
                                          - np.median(before[:, 11:15], axis=0)))
                low, median, high = np.quantile(changes, [.25, .5, .75], axis=0)
                for ax, lo, mid, hi in zip(axes, low, median, high):
                    ax.hlines(index + offset, lo, hi, color=color, lw=2)
                    ax.plot(mid, index + offset, "o", color=color, ms=5)
            labels.append(f"{NAMES[source]} → {NAMES[target]}")
    for ax, title in zip(axes, ("Swap", "Delete", "Add", "One-point")):
        ax.set_title(title, fontsize=11)
        for separator in separators:
            ax.axhline(separator, color=".55", ls="--", lw=.8, zorder=1)
        ax.grid(False, axis="y")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_yticks(range(len(labels)), labels, fontsize=9)
    axes[0].invert_yaxis()
    fig.legend(handles=[
        Line2D([], [], color="tab:green", marker="o", label="Runtime-modified"),
        Line2D([], [], color="tab:blue", marker="o", label="Gene-encoded"),
    ], loc="outside upper center", ncols=2, frameon=False)
    fig.supxlabel("Change in mutation rate (pp)", fontsize=11)
    for ext in ("pdf", "png"):
        fig.savefig(OUTPUT / f"transfer_operator_changes.{ext}", dpi=300)


if __name__ == "__main__":
    main()
