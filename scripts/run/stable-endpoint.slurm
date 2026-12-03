#!/bin/bash
#SBATCH --account=def-skelly
#SBATCH --job-name=stable-endpoint
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=5
#SBATCH --mem=12G
#SBATCH --time=10:00:00
#SBATCH --output=stable-endpoint-%A_%a.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
if [[ $2 == summarize ]]; then
    exec python3 scripts/analysis/stable_endpoint.py summarize --out "$1"
fi
python3 scripts/analysis/stable_endpoint.py task --out "$1" --variant "$2" --index "${SLURM_ARRAY_TASK_ID:?}"
