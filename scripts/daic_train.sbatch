#!/bin/bash
# One job of the proof of training (step P8, D79): CPU only. Each training (learner + its simulator server) gets one CPU.
# The learner and the server wait for each other, so one CPU is enough for both.
#
# Submit from the repo root, after kinit:
#   sbatch --export=ALL,MODE=timing,ENV_ID=MergeEnv-v0 scripts/daic_train.sbatch
#   sbatch --time=<h:mm:ss> --export=ALL,MODE=pilot,ENV_ID=MergeEnv-v0,SEED=2100,STEPS=1000000 --cpus-per-task=1 scripts/daic_train.sbatch
#   sbatch --time=<h:mm:ss> --export=ALL,MODE=pair,ENV_ID=MergeEnv-v0,SEED=2000,STEPS=<N> scripts/daic_train.sbatch
#
# MODE=timing: both simulators at the same time, 2,048 steps of descent or 3,000 of merge, seed 1, in a temporary folder.
#   The result is the line "... h for 1,000,000 steps" of each simulator, in the log. Time limit of a run = 1.5 x the estimate (D79).
# MODE=pilot: the port only. MODE=pair: both simulators with the same seed, on this node. AGAIN=1: the earlier job with this name broke.
#
# Before the first job: run scripts/daic_check.sh. The folder logs/ must exist (it is not in git): Slurm does not make it. BLUESKY_PYTHON and PORT_PYTHON below must exist, and the BlueSky venv must have Stable-Baselines3 2.8.0
# (the script stops with a clear message if not).
#
#SBATCH --job-name=hijax_p8
#SBATCH --account=daic-ae-asm-giovan
#SBATCH --partition=all
#SBATCH --gres=none
#SBATCH --time=00:20:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --output=logs/slurm_%x_%j.out

set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
export BLUESKY_PYTHON="${BLUESKY_PYTHON:-$HOME/linuxhome/venvs/bluesky-transformer/bin/python}"
export PORT_PYTHON="${PORT_PYTHON:-$HOME/linuxhome/venvs/hijax-bluesky/bin/python}"
MODE="${MODE:?timing, pilot or pair}"; ENV_ID="${ENV_ID:?DescentEnv-v0 or MergeEnv-v0}"
OPTIONS=(--env "$ENV_ID"); [ "${AGAIN:-0}" = 1 ] && OPTIONS+=(--again)
case "$MODE" in
    timing) SIMULATORS="bluesky port"; SEED=1; [ "$ENV_ID" = MergeEnv-v0 ] && STEPS=3000 || STEPS=2048
            OUT=$(mktemp -d); trap 'rm -rf "$OUT"' EXIT; OPTIONS+=(--out "$OUT") ;;
    pilot)  SIMULATORS="port" ;;
    pair)   SIMULATORS="bluesky port" ;;
    *)      echo "MODE is $MODE. It must be timing, pilot or pair." >&2; exit 2 ;;
esac
: "${SEED:?}" "${STEPS:?}"
for python in "$BLUESKY_PYTHON" "$PORT_PYTHON"; do
    [ -x "$python" ] || { echo "There is no Python at $python." >&2; exit 2; }
done
mapfile -t CPUS < <("$PORT_PYTHON" -c 'import os; print(*sorted(os.sched_getaffinity(0)), sep="\n")')
echo "$(hostname), CPUs ${CPUS[*]}, $(git log -1 --format='commit %h'), $(git status --short -uno | wc -l) changed files"
i=0; declare -A JOBS
for simulator in $SIMULATORS; do
    taskset -c "${CPUS[$((i % ${#CPUS[@]}))]}" "$BLUESKY_PYTHON" scripts/train_pair.py "${OPTIONS[@]}" \
        --simulator "$simulator" --seed "$SEED" --steps "$STEPS" &
    JOBS[$simulator]=$!; i=$((i + 1))
done
code=0
for simulator in "${!JOBS[@]}"; do
    wait "${JOBS[$simulator]}"; c=$?
    echo "$simulator exit code: $c"; [ $c -eq 0 ] || code=1
done
exit $code
