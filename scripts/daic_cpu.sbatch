#!/bin/bash
# CPU test of hijax-bluesky on a DAIC node with AVX-512 (gpu54; another node: sbatch --nodelist=<node>): the test suite, the slow tests of descent and
# vertical_cr, then these two tasks against their records. No GPU is used.
#
# Submit from the repo root:
#   sbatch --export=ALL,UV_PROJECT_ENVIRONMENT=$HOME/linuxhome/venvs/hijax-bluesky scripts/daic_cpu.sbatch
#
# Output: logs/slurm_hijax_avx512_<job>.out, results/cpu_tests_<job>.txt, results/p5b_daic_cpu_<job>.json.
# The log must say "AVX-512: True". A test that fails is a result: report the numbers, do not change a limit.
#
#SBATCH --job-name=hijax_avx512
#SBATCH --account=daic-ae-asm-giovan
#SBATCH --partition=all
#SBATCH --nodelist=gpu54
#SBATCH --time=02:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=logs/slurm_%x_%j.out

set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
PY="${UV_PROJECT_ENVIRONMENT:-.venv}/bin/python"
if [ ! -f scripts/daic_cpu.sbatch ] || [ ! -x "$PY" ]; then
    echo "Submit from the repo root, with a venv at $PY." >&2
    exit 2
fi
export JAX_PLATFORMS=cpu
JOB="${SLURM_JOB_ID:-local}"
OUT="results/cpu_tests_${JOB}.txt"
{
    hostname; git log -1 --format="commit %h"; git status --short -uno
    PYTHONPATH=tests "$PY" -c "import backend; print('AVX-512:', backend.numpy_uses_avx512())"
    "$PY" -m pytest -q -rs -p no:cacheprovider
    echo "pytest exit code: $?"
    "$PY" -m pytest -q -p no:cacheprovider -m slow tests/test_vertical_tasks.py
    echo "pytest slow exit code: $?"
} 2>&1 | tee "$OUT"
"$PY" scripts/measure_gym_tasks.py --name "p5b_daic_cpu_${JOB}" --workers "${SLURM_CPUS_PER_TASK:-4}" \
    --files $(cd tests/golden && ls gym_descent_*.npz gym_vertical_cr_*.npz | sed 's/^gym_//; s/\.npz$//')
echo "measure exit code: $?"
