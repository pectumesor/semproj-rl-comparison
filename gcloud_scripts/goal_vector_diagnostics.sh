#!/usr/bin/env bash
# Google Cloud copy of scripts/goal_vector_diagnostics.sh, written by gcloud_scripts/convert_euler_scripts.sh: edit the
# Euler script and rerun the converter. Times and memory in the comments were measured on Euler.
# Why the goal vector hurts the LSTM in mazes (plan: E6, Nov 22): scripts/goal_vector_diagnostics.py on a finished
# sweep's checkpoints, in their training room, medium/hard_maze and 4 held-out mazes, with and without the goal slot.
# One sbatch job per shard, then the table. No new training.
#   bash gcloud_scripts/goal_vector_diagnostics.sh                                          # E6, from the repo root on the login node
#   bash gcloud_scripts/goal_vector_diagnostics.sh e3_information 20261110205630 8 pinfo:none_ggrid:False
set -euo pipefail

JIT_ID=active-grace-5160
PROJECT_NAME=semproj
SCRATCH=/projects/${JIT_ID}/results/${PROJECT_NAME}   # project disk, deleted when the JIT project expires
VENV=/projects/${JIT_ID}/venvs/${PROJECT_NAME}   # gcloud_scripts/build_venv.sh
export SBATCH_ACCOUNT=${JIT_ID} SBATCH_PARTITION=cpun4s80   # for every sbatch in this script
# W&B offline: ~140 runs initialising online at once all died in wandb.login / wandb.init (Dec 7, even at
# a 600 s timeout; one run alone took 2 s) and still ended COMPLETED. Each training run uploads itself
# while it trains (train.py: wandb beta sync --live); the end-of-sweep summary runs need a wandb sync.
# The submitit jobs inherit these
export WANDB_MODE=offline WANDB_LIVE_SYNC=1 WANDB_INIT_TIMEOUT=600 WANDB_X_SERVICE_WAIT=300
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

SWEEP=${1:-e6_transfer}
TIMESTAMP=${2:-20261121_183614}
SHARDS=${3:-10}
FILTER=${4:-}
PYTHON=${VENV}/bin/python   # uv's standalone python: no LD_LIBRARY_PATH needed, unlike conda's
OUT=${SCRATCH}/${SWEEP}/goal_diagnostics_logs
mkdir -p "${OUT}"
ROOMS='rooms/medium_maze.json rooms/hard_maze.json rooms/procgen/test_00.json rooms/procgen/test_01.json rooms/procgen/test_02.json rooms/procgen/test_03.json'

# The venv's python directly, no activate inside --wrap (conda's left the jobs on the system python, Nov 19)
JOBS=()
for ((shard = 0; shard < SHARDS; shard++)); do
    JOBS+=("$(sbatch --parsable --job-name="goal_diag_${SWEEP}_${shard}" --time=12:00:00 --ntasks=1 --cpus-per-task=1 \
        --mem-per-cpu=4G --output="${OUT}/shard_${shard}_%j.out" --wrap="
        export OMP_NUM_THREADS=1 SDL_VIDEODRIVER=dummy WANDB_MODE=disabled
        cd ${PROJECT_ROOT}
        ${PYTHON} scripts/goal_vector_diagnostics.py --root ${SCRATCH} --sweep ${SWEEP} --timestamp ${TIMESTAMP} \
            --rooms ${ROOMS} --home --ablate --max-steps 4096 ${FILTER:+--filter ${FILTER}} --shard ${shard}/${SHARDS}")")
done
sbatch --job-name="goal_diag_${SWEEP}_summary" --time=00:30:00 --ntasks=1 --cpus-per-task=1 --mem-per-cpu=4G \
    --dependency="afterany:$(IFS=:; echo "${JOBS[*]}")" --output="${OUT}/summary_%j.out" --wrap="
    export OMP_NUM_THREADS=1
    cd ${PROJECT_ROOT}
    ${PYTHON} scripts/goal_vector_diagnostics.py --root ${SCRATCH} --sweep ${SWEEP} --timestamp ${TIMESTAMP} --summary"
echo "Submitted ${SHARDS} shards (${JOBS[*]}) and the summary for ${SWEEP} ${TIMESTAMP}"
