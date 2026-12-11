#!/bin/bash
#SBATCH --account=def-skelly
#SBATCH --job-name=neutrality
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=5
#SBATCH --mem=12G
#SBATCH --time=3-00:00:00
#SBATCH --output=stable-endpoint-%A_%a.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
args=("$2" --out "$1" --generations "$3")
if [[ $2 == trajectory ]]; then
    args+=(--index "${SLURM_ARRAY_TASK_ID:?}")
fi
exec python3 scripts/analysis/stable_endpoint.py "${args[@]}"
