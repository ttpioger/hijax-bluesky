#!/bin/bash
# Is the SAC learner of merge faster on a GPU of DAIC than on one CPU, and can a GPU training be repeated exactly? (D88)
# No simulator and no training: scripts/learner_speed.py with made-up numbers. About 5 minutes.
#
# Submit from the repo root, after kinit:  sbatch scripts/daic_learner.sbatch
# Result: the lines "ms per step" in logs/slurm_hijax_learner_<job>.out
#
#SBATCH --job-name=hijax_learner
#SBATCH --account=daic-ae-asm-giovan
#SBATCH --partition=all
#SBATCH --gres=gpu:1
#SBATCH --time=00:20:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=logs/slurm_%x_%j.out

set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
PY="${BLUESKY_PYTHON:-$HOME/linuxhome/venvs/bluesky-transformer/bin/python}"
export OMP_NUM_THREADS=1
mapfile -t CPUS < <("$PY" -c 'import os; print(*sorted(os.sched_getaffinity(0)), sep="\n")')
echo "$(hostname), CPUs ${CPUS[*]}, $(git log -1 --format='commit %h')"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
go() { taskset -c "$1" "$PY" -W ignore scripts/learner_speed.py "$2" "$3" 2>&1 | tail -1; }
echo "one at a time"
for case in base fused gpu gpu base; do go "${CPUS[0]}" $case 3000; done
echo "three at a time, as in the pilot"
for case in base gpu; do for i in 0 1 2; do go "${CPUS[$((i % ${#CPUS[@]}))]}" $case 3000 & done; wait; done
