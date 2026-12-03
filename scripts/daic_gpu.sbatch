#!/bin/bash
# GPU test of hijax-bluesky on the DAIC cluster: the test suite on the GPU, the machine check
# (same flights as the laptop?), then the speed benchmark.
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
# results/benchmark_daic_gpu_obs_<job>.json.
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
"$PY" -m pytest -q -p no:cacheprovider 2>&1 | tee "results/gpu_tests_${JOB}.txt"
echo "pytest exit code: ${PIPESTATUS[0]}" | tee -a "results/gpu_tests_${JOB}.txt"

# 2. Machine check: the same recorded flights on the GPU and on the CPU of this node.
#    Compare with the laptop file results/fingerprint_laptop_cpu.json (in the repo).
"$PY" scripts/fingerprint.py --name "daic_gpu_${JOB}"
JAX_PLATFORMS=cpu "$PY" scripts/fingerprint.py --name "daic_cpu_${JOB}"
for OTHER in "daic_cpu_${JOB}" "daic_gpu_${JOB}"; do
    echo "== laptop_cpu against ${OTHER} =="
    "$PY" scripts/fingerprint.py --compare results/fingerprint_laptop_cpu.json "results/fingerprint_${OTHER}.json"
done 2>&1 | tee "results/fingerprint_compare_${JOB}.txt"

# 3. The speed benchmark. Loop "scan" only for the large batches (the host loop is limited by Python).
"$PY" scripts/benchmark.py --name "daic_gpu_${JOB}" \
    --batch 1 64 1024 4096 16384 65536 --decisions 100 --loops scan host
echo "benchmark exit code: $?"

# 4. The same with the observation and the reward (extras/batch_env.py), compiled loop only.
"$PY" scripts/benchmark.py --name "daic_gpu_obs_${JOB}" --env obs \
    --batch 1 64 1024 4096 16384 65536 --decisions 100 --loops scan
echo "benchmark with observation exit code: $?"
