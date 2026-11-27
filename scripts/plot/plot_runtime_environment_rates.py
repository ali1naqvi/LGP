"""Compare runtime-modified elite trajectories and available champions."""
import importlib.util
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "output/mutation_investigation"
ENVIRONMENTS = (
    ("mountaincar_continuous_execution_modified_rates", "Mountain Car", "#8529a3"),
    ("pendulum_execution_modified_rates", "Pendulum", "#bc2450"),
    ("acrobot_execution_modified_rates", "Acrobot", "#79503a"),
    ("reacher_execution_modified_rates_regular", "Reacher", "#444444"),
)


def main():
    path = Path(__file__).parent / "alife_scripts/tpg-plot-mutation-rates.py"
    spec = importlib.util.spec_from_file_location("rate_reader", path)
    reader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reader)
    fig, axes = plt.subplots(5, 1, sharex=True, figsize=(3.5, 6.3), layout="constrained")
    handles = []
    for experiment, label, color in ENVIRONMENTS:
        folder = ROOT / "experiments" / experiment
        elite_runs, generations = reader.load_runs(folder / "logs/selection", 5000)
        champion_runs, checkpoints = reader.load_best_runs(folder, 5000)
        for ax, rate in zip(axes, ("swap", "delete", "add", "mutate", "decoy")):
            key = f"elite_avg_output_rate_{rate}"
            elite = [np.median([run[g][key] for run in elite_runs if g in run]) for g in generations]
            champion = [np.median([run[g][key] for run in champion_runs if g in run]) for g in checkpoints]
            ax.plot(generations, elite, color=color, lw=1)
            ax.plot(checkpoints, champion, color=color, marker="D", ms=4,
                    markerfacecolor="white", ls="--", lw=1)
        handles.append(Line2D([], [], color=color, label=label))
        print(label, len(elite_runs), len(champion_runs), checkpoints, flush=True)
    for ax, label in zip(axes, ("Swap", "Delete", "Add", "One-point", "Decoy")):
        ax.set_title(label, loc="left", fontsize=9)
        ax.tick_params(labelsize=8)
        ax.set_xlim(0, 5150)
        ax.grid(axis="y", alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
    handles.extend([Line2D([], [], color=".25", label="All elite teams"),
                    Line2D([], [], color=".25", marker="D", markerfacecolor="white",
                           ls="none", label="Best individual")])
    fig.legend(handles=handles, ncols=2, loc="outside lower center", fontsize=8, frameon=False)
    fig.supylabel("Mutation rate", fontsize=9)
    axes[-1].set_xlabel("Generation", fontsize=9)
    for ext in ("pdf", "png"):
        fig.savefig(OUTPUT / f"runtime_environment_rates.{ext}", dpi=240)


if __name__ == "__main__":
    main()
