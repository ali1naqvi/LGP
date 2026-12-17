# Paired runtime mutation ablation

Run from the repository root using the training build dependencies, Python 3.9+
and MuJoCo with GLFW. Set MUJOCO_DIR to the MuJoCo installation containing
include/ and lib/ if it is outside the compiler search paths.

```sh
python3 scripts/analysis/run_ablation.py --plan
python3 scripts/analysis/run_ablation.py --pilot --jobs 4
python3 scripts/analysis/run_ablation.py --jobs 4
python3 scripts/analysis/analyze_ablation.py --epsilon 0
```

For classic control alone append
`--tasks acrobot pendulum mountaincar_continuous` to runner commands.
Pilot mode takes the first team by ID in the first matched seed per task,
across all six generations. It is a functional check only.

For a Slurm array, build once with `python3 scripts/analysis/run_ablation.py --build-only`.
Use the plan count minus one as the last zero-based index (currently 515).
Keep the checkpoint set and task order fixed. Run this inside each array job.

```sh
python3 scripts/analysis/run_ablation.py --worker build/ablation_worker/ablation_worker --index "$SLURM_ARRAY_TASK_ID"
```

Each task uses the intersection of seed IDs across 0 through 5000 every 1000.
Only cp.GENERATION.SEED.0.rslt is used. Completed CSVs are skipped. Use a fresh
--output directory when changing checkpoints, code or configs. Analyze after
all jobs finish. Pass the resulting full/r20_e20 folder to the analyzer if
using a custom output root.

Each team contributes 20 independent mutation draws. The mask records baseline
activation requests with bits 1 swap, 2 deletion, 4 insertion and 8 point.
Execution follows the engine order. Toggling one request preserves the other
draws, including background constant mutation. Earlier edits can change later
targets or eligibility. Ineligible focal edits have blank effects. Each child
uses the same 20 training seeds (episode index times 42), with register
carryover within a child. Delta is the difference in mean return ON minus OFF.

Analysis uses exact equality for neutrality by default. Set --epsilon in return
units for sensitivity analyses. Undefined correlations are blank. Seed means
use defined checkpoints only within complete six-checkpoint runs. Tests use
two-sided signed ranks across seeds, dropping zeros, with Holm correction
across task/operator combinations separately for each metric. Deleterious
fraction is primary. Use checkpoints.csv for population means and correlations.
