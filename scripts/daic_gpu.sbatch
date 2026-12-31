#!/bin/bash
# GPU test of hijax-bluesky on the DAIC cluster: the test suite on the GPU, the machine check
# (same flights as the laptop?), the speed benchmark, then the BlueSky Gym tasks against their records.
#
# One time, on the login node, in the repo root (installs the NVIDIA build of jax):
#   uv sync --extra scenario --extra wrappers --extra gpu
# The venv can live outside the repo: set UV_PROJECT_ENVIRONMENT before "uv sync" and before "sbatch".
#
# Submit from the repo root:
#   mkdir -p logs
#   sbatch scripts/daic_gpu.sbatch
#
# Output: logs/slurm_hijax_gpu_<job>.out, results/gpu_tests_<job>.txt, results/fingerprint_*_<job>.json,
# results/fingerprint_compare_<job>.txt, results/benchmark_daic_gpu_<job>.json,
# results/benchmark_daic_gpu_obs_<job>.json, results/gym_tasks_daic_gpu_<job>.json,
# results/gym_tasks_daic_cpu_<job>.json, results/gym_tasks_daic_<job>.txt.
# Without the two benchmarks (parts 3 and 4): add SKIP_BENCHMARK=1 to --export.
# The tests compare with BlueSky records in float64. Their limits were measured on a CPU. A test that fails
# on the GPU is a result: report the numbers, do not change a limit.
#
#SBATCH --job-name=hijax_gpu
#SBATCH --account=daic-ae-asm-giovan
#SBATCH --partition=all
#SBATCH --time=02:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --output=logs/slurm_%x_%j.out

set -uo pipefail

cd "$SLURM_SUBMIT_DIR"
if [ ! -f scripts/benchmark.py ]; then
    echo "Submit from the repo root (scripts/benchmark.py not found in $PWD)." >&2
    exit 2
fi
PY="${UV_PROJECT_ENVIRONMENT:-.venv}/bin/python"
if [ ! -x "$PY" ]; then
    echo "No venv at $PY. Run 'uv sync --extra scenario --extra wrappers --extra gpu' on the login node first." >&2
    exit 2
fi
mkdir -p results
JOB="${SLURM_JOB_ID:-local}"

nvidia-smi
"$PY" -c "import jax; print('jax', jax.__version__, 'backend', jax.default_backend(), jax.devices())"
if [ "$("$PY" -c "import jax; print(jax.default_backend())")" != "gpu" ]; then
    echo "JAX does not use the GPU. Stop." >&2
    exit 3
fi

# 1. The test suite on the GPU (float64). A failure does not stop the job.
{ hostname; git log -1 --format="commit %h"; git status --short -uno; } 2>&1 | tee "results/gpu_tests_${JOB}.txt"
"$PY" -m pytest -q -p no:cacheprovider 2>&1 | tee -a "results/gpu_tests_${JOB}.txt"
echo "pytest exit code: ${PIPESTATUS[0]}" | tee -a "results/gpu_tests_${JOB}.txt"

# 2. Machine check: the same recorded flights on the GPU and on the CPU of this node.
#    Compare with the laptop file results/fingerprint_laptop_cpu.json (in the repo).
"$PY" scripts/fingerprint.py --name "daic_gpu_${JOB}"
JAX_PLATFORMS=cpu "$PY" scripts/fingerprint.py --name "daic_cpu_${JOB}"
for OTHER in "daic_cpu_${JOB}" "daic_gpu_${JOB}"; do
    echo "== laptop_cpu against ${OTHER} =="
    "$PY" scripts/fingerprint.py --compare results/fingerprint_laptop_cpu.json "results/fingerprint_${OTHER}.json"
done 2>&1 | tee "results/fingerprint_compare_${JOB}.txt"

if [ "${SKIP_BENCHMARK:-0}" != "1" ]; then
# 3. The speed benchmark. Loop "scan" only for the large batches (the host loop is limited by Python).
"$PY" scripts/benchmark.py --name "daic_gpu_${JOB}" \
    --batch 1 64 1024 4096 16384 65536 --decisions 100 --loops scan host
echo "benchmark exit code: $?"

# 4. The same with the observation and the reward (extras/batch_env.py), compiled loop only.
"$PY" scripts/benchmark.py --name "daic_gpu_obs_${JOB}" --env obs \
    --batch 1 64 1024 4096 16384 65536 --decisions 100 --loops scan
echo "benchmark with observation exit code: $?"
fi

# 5. The BlueSky Gym tasks against the 70 recorded episodes (36 P3 + 10 merge + 24 P5b; tests/golden/gym_*.npz).
#    On the GPU: one process; the plain JAX flight for the first 300 updates of each episode only
#    (plain JAX is slow on a GPU); the flight and the decisions with jit for all updates.
#    On the CPU of this node: all updates, and the decisions in plain JAX too. Compare both files
#    with results/gym_tasks_laptop_cpu_2026-12-27_p4.json (46 episodes) and results/p5b_measure104.json
#    (descent and vertical_cr), both in the repo. The time of this part on a
#    GPU was not measured before the first job.
{
    echo "== gym tasks on the GPU =="
    "$PY" scripts/measure_gym_tasks.py --name "gym_tasks_daic_gpu_${JOB}" --workers 1 --eager-updates 300 --merge --vertical
    echo "gym tasks on the GPU exit code: $?"
    echo "== gym tasks on the CPU of this node =="
    JAX_PLATFORMS=cpu "$PY" scripts/measure_gym_tasks.py --name "gym_tasks_daic_cpu_${JOB}" \
        --workers "${SLURM_CPUS_PER_TASK:-4}" --eager-steps --merge --vertical
    echo "gym tasks on the CPU exit code: $?"
} 2>&1 | tee "results/gym_tasks_daic_${JOB}.txt"
