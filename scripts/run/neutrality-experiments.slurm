#!/bin/bash
#SBATCH --account=def-skelly
#SBATCH --job-name=submit-neutrality
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=10:00:00
#SBATCH --output=submit-neutrality-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
: "${SCRATCH:?Set SCRATCH to a shared output directory}"

python3 scripts/analysis/stable_endpoint.py submit --edits-per-operator 50 \
    --out "$SCRATCH/lgp-stable-trajectory"
python3 scripts/analysis/stable_endpoint.py submit --generation 5000 --edits-per-operator 1000 \
    --out "$SCRATCH/lgp-stable-endpoint-1000"
