"""Plot normalized training scores and mutation rates for dynamic Acrobot."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from plot_mutation_validation_comparison import COLORS

ROOT = Path(__file__).resolve().parents[2]
FIXED_MASS_AFTER = 5000
LAST_GENERATION = 6000
rates = ("swap", "delete", "add", "mutate")
n_rates = len(rates)
fields = [f"elite_avg_{stage}_rate_{rate}" for stage in ("start", "output") for rate in rates]
fig, axes = plt.subplots(n_rates + 1, 1, sharex=True, figsize=(4, 6.45), layout="constrained")
score_ax, *rate_axes = axes
variants = (
    ("execution_modified_rates", "Runtime-modified", COLORS[0]),
    ("fixed_individual", "Gene-encoded", COLORS[1]),
    ("fixed_rates", "Static", COLORS[2]),
)
variant_runs = []
for variant, label, color in variants:
    folder = ROOT / "experiments/acrobot_dynamic" / variant
    continuation = ROOT / "experiments/acrobot_dynamic_frozen" / variant
    runs_by_seed = {}
    for source, phase in ((folder, range(FIXED_MASS_AFTER + 1)),
                          (continuation, range(FIXED_MASS_AFTER + 1, LAST_GENERATION + 1))):
        for seed in sorted(source.glob("seed_*")):
            path, = (seed / "logs/selection").glob("selection.*.csv")
            run = runs_by_seed.setdefault(seed.name, {})
            with path.open() as handle:
                for row in csv.DictReader(handle):
                    generation = int(row["generation"])
                    if generation in phase:
                        run[generation] = [float(row[field]) for field in fields] + [float(row["best_fitness"])]
    runs = list(runs_by_seed.values())
    variant_runs.append((variant, label, color, runs))

best_score = max(values[-1] for _, _, _, runs in variant_runs
                 for run in runs for values in run.values())
print("Best observed training score:", best_score)
for variant, label, color, runs in variant_runs:
    for run in runs:
        starting_score = run[0][-1]
        assert starting_score < best_score
        for values in run.values():
            values[-1] = max(0., (values[-1] - starting_score) / (best_score - starting_score))
    assert all(any(g in run for run in runs) for g in range(LAST_GENERATION + 1))
    generations = sorted(set().union(*runs))
    lower, median, upper = np.stack([
        np.quantile([run[g] for run in runs if g in run], [.25, .5, .75], axis=0)
        for g in generations
    ], axis=1)
    print(label, len(runs), sum(LAST_GENERATION in run for run in runs),
          "start equals output:", np.array_equal(median[:, :n_rates], median[:, n_rates:2*n_rates]))
    score_ax.fill_between(generations, lower[:, -1], upper[:, -1], color=color, alpha=.14, linewidth=0)
    score_ax.plot(generations, median[:, -1], color=color, lw=1.6)
    if variant == "fixed_rates":
        # Both phases configure these probabilities at 0.1. The static
        # logs contain zero placeholders for rates.
        for ax in rate_axes:
            ax.axhline(.1, color=color, lw=1.4, zorder=.8)
        continue
    for i, ax in enumerate(rate_axes):
        output = i + n_rates
        ax.fill_between(generations, lower[:, output], upper[:, output], color=color, alpha=.14, linewidth=0)
        ax.plot(generations, median[:, output], color=color, lw=1.6)
        ax.plot(generations, median[:, i], color=color, lw=1, ls="--")
handles = [Line2D([], [], color=color, label=label) for _, label, color in variants]
handles += [Line2D([], [], color=".25", label="Output"),
            Line2D([], [], color=".25", ls="--", label="Starting")]
fig.legend(handles=handles, ncols=2, loc="outside lower center", frameon=True,
           edgecolor=".8", fancybox=False, fontsize=9)
for ax, title in zip(axes, ("Normalized performance", "Swap", "Delete", "Add", "One-point")):
    ax.set_title(title, loc="left", fontsize=10)
    ax.set_xlim(0, LAST_GENERATION)
    ax.axvspan(FIXED_MASS_AFTER, LAST_GENERATION, color="0.93", zorder=0)
    ax.axvline(FIXED_MASS_AFTER, color="0.5", lw=.8)
    ax.grid(axis="y", alpha=.2)
    ax.spines[["top","right"]].set_visible(False)
score_ax.set_ylim(0, 1.04)
score_ax.set_yticks([0, .5, 1], ["0.0", "0.5", "1.0"])
fig.supylabel("Proportion", y=.49)
axes[0].text(5500, 1.04, "Fixed mass", transform=axes[0].get_xaxis_transform(),
             ha="center", va="bottom", fontsize=8)
axes[-1].set_xlabel("Generation")
stem = ROOT / "output/acrobot_dynamic_rates/dynamic_four_operators"
stem.parent.mkdir(parents=True, exist_ok=True)
for ext in ("pdf","png"):
    fig.savefig(stem.with_suffix("." + ext), dpi=220)
