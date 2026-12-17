#!/bin/bash
#SBATCH --account=def-skelly
#SBATCH --job-name=mutation-controls
#SBATCH --ntasks=21
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=6G
#SBATCH --time=0-23:00:00
#SBATCH --output=mutation-controls-%A_%a.out
#SBATCH --error=mutation-controls-%A_%a.err
set -euo pipefail
cd "${1:?Use rerun-mutation-controls.slurm}"
sha256sum --check --quiet SHA256SUMS
# Use the array CPU allocation even if the build job exported cpu=4.
unset SLURM_TRES_PER_TASK
unset SLURM_MEM_PER_NODE SLURM_MEM_PER_GPU
export OMP_NUM_THREADS=1
exec python3 mutation_control.py "${2:?Missing stage}" "${SLURM_ARRAY_TASK_ID:?}"
