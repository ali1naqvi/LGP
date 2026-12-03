#!/bin/bash
#SBATCH --account=def-skelly
#SBATCH --job-name=transfer-runtime-frozen
#SBATCH --array=1-120%4
#SBATCH --ntasks=21
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=6G
#SBATCH --time=0-23:00:00
#SBATCH --output=transfer-runtime-frozen-%A_%a.out
#SBATCH --error=transfer-runtime-frozen-%A_%a.err

set -euo pipefail
export TPG=${TPG:-${SLURM_SUBMIT_DIR:?Submit from the repository root}}
index=${SLURM_ARRAY_TASK_ID:?Submit as a Slurm array}
directions=(pendulum-acrobot pendulum-mountaincar mountaincar-acrobot mountaincar-pendulum acrobot-mountaincar acrobot-pendulum)
if (( index < 1 || index > 20 * ${#directions[@]} )); then
    echo "Expected an array index from 1 through 120" >&2
    exit 2
fi
direction=${directions[(index - 1) / 20]}
export SLURM_ARRAY_TASK_ID=$(( (index - 1) % 20 + 1 ))
last_generation=${1:-10000}
if (( $# > 0 )); then shift; fi
exec bash "$TPG/scripts/run/transfer-$direction.slurm" execution_modified_rates_frozen "$last_generation" "$@"
