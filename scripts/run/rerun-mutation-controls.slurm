#!/bin/bash
#SBATCH --account=def-skelly
#SBATCH --job-name=prepare-mutation-controls
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=prepare-mutation-controls-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
root="$PWD/experiments/verified_mutation_controls/${SLURM_JOB_ID:?}"
mkdir -p "$(dirname "$root")"
mkdir "$root"
cmake --build build --config Release --target TPGExperimentMPI --parallel "${SLURM_CPUS_PER_TASK:-4}"
binary=build/release/experiments/TPGExperimentMPI
if ! grep -aqF 'verify_mutation_condition' "$binary"; then
    echo "Executable lacks founder verification. Check the build directory and source revision." >&2
    exit 1
fi
# Both stages run the same frozen executable, scripts and input files.
cp "$binary" scripts/run/mutation-control-task.slurm scripts/run/mutation_control.py "$root/"
cp configs/{acrobot,pendulum,mountaincar_continuous}_execution_modified_rates.yaml "$root/"
cd "$root"
sha256sum TPGExperimentMPI *.yaml mutation_control.py mutation-control-task.slurm > SHA256SUMS
# Keep the build allocation's CPU and memory requests out of both arrays.
unset SLURM_CPUS_PER_TASK SLURM_TRES_PER_TASK
unset SLURM_MEM_PER_NODE SLURM_MEM_PER_GPU SLURM_MEM_PER_CPU
smoke=$(sbatch --parsable --array=1-15%4 --time=00:30:00 --job-name=check-mutation \
    "$root/mutation-control-task.slurm" "$root" smoke)
smoke=${smoke%%;*}
echo "Verification array $smoke in $root"
sbatch --array=1-300%4 --dependency="afterok:$smoke" --kill-on-invalid-dep=yes \
    "$root/mutation-control-task.slurm" "$root" full
