#!/bin/bash
#SBATCH --account=def-skelly
#SBATCH --job-name=mutation-controls
#SBATCH --array=1-300%4
#SBATCH --ntasks=21
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=6G
#SBATCH --time=10:00:00
#SBATCH --output=mutation-controls-%A_%a.out
#SBATCH --error=mutation-controls-%A_%a.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
root="$PWD/experiments/verified_mutation_controls/${SLURM_ARRAY_JOB_ID:?}"
mkdir -p "$root"
# The first task to start snapshots the inputs for the entire array.
(
    python3 -c 'import fcntl; fcntl.flock(9, fcntl.LOCK_EX)'
    if [[ ! -f "$root/SHA256SUMS" ]]; then
        binary=build/release/experiments/TPGExperimentMPI
        if [[ ! -x $binary ]] || ! grep -aqF 'verify_mutation_condition' "$binary"; then
            echo "Executable missing or lacks founder verification. Rebuild TPGExperimentMPI." >&2
            exit 1
        fi
        cp "$binary" scripts/run/mutation_control.py "$root/"
        cp configs/{acrobot,pendulum,mountaincar_continuous}_execution_modified_rates.yaml "$root/"
        cd "$root"
        sha256sum TPGExperimentMPI *.yaml mutation_control.py > SHA256SUMS.tmp
        mv SHA256SUMS.tmp SHA256SUMS
    fi
) 9>"$root/.snapshot.lock"
cd "$root"
sha256sum --check --quiet SHA256SUMS
unset SLURM_TRES_PER_TASK SLURM_MEM_PER_NODE SLURM_MEM_PER_GPU
export OMP_NUM_THREADS=1
exec python3 mutation_control.py "${SLURM_ARRAY_TASK_ID:?}"
