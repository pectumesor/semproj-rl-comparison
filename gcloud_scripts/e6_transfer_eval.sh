#!/usr/bin/env bash
# Google Cloud copy of scripts/e6_transfer_eval.sh, written by gcloud_scripts/convert_euler_scripts.sh: edit the
# Euler script and rerun the converter. Times and memory in the comments were measured on Euler.
# E6 tier 1: zero-shot transfer of a finished sweep's checkpoints (scripts/transfer_eval.py), no new training.
# Default: E3 (four_room and C_maze, random goals, colour off, the goal told or not), scored on the other hand-made
# rooms and the held-out procedural mazes with the training sensor. One sbatch job per shard, then the table.
#   bash gcloud_scripts/e6_transfer_eval.sh                                   # from the repo root on the login node
#   bash gcloud_scripts/e6_transfer_eval.sh e4_stage3 20261107093012 8
#   bash gcloud_scripts/e6_transfer_eval.sh e6_transfer 20261121_183614 5 '"rooms/procgen/perfect15x6_*.json"'   # other targets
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

SWEEP=${1:-e3_information}
TIMESTAMP=${2:-20261110205630}
SHARDS=${3:-8}
PYTHON=${VENV}/bin/python   # uv's standalone python: no LD_LIBRARY_PATH needed, unlike conda's
OUT=${SCRATCH}/${SWEEP}/transfer_logs
mkdir -p "${OUT}"
# Quoted, so transfer_eval.py expands the procgen glob itself. Targets that already have results are skipped, so a
# new tier of mazes (4th argument) only scores those
ROOMS=${4:-'rooms/four_room.json rooms/C_maze.json rooms/medium_maze.json rooms/hard_maze.json rooms/cross_room.json "rooms/procgen/test_*.json"'}

# The venv's python directly, no activate inside --wrap (conda's left the jobs on the system python, Nov 19)
JOBS=()
for ((shard = 0; shard < SHARDS; shard++)); do
    JOBS+=("$(sbatch --parsable --job-name="transfer_${SWEEP}_${shard}" --time=24:00:00 --ntasks=1 --cpus-per-task=1 \
        --mem-per-cpu=4G --output="${OUT}/shard_${shard}_%j.out" --wrap="
        export OMP_NUM_THREADS=1 SDL_VIDEODRIVER=dummy WANDB_MODE=disabled
        cd ${PROJECT_ROOT}
        ${PYTHON} scripts/transfer_eval.py --root ${SCRATCH} --sweep ${SWEEP} --timestamp ${TIMESTAMP} \
            --rooms ${ROOMS} --max-steps 4096 --shard ${shard}/${SHARDS}")")
done
sbatch --job-name="transfer_${SWEEP}_summary" --time=00:30:00 --ntasks=1 --cpus-per-task=1 --mem-per-cpu=4G \
    --dependency="afterany:$(IFS=:; echo "${JOBS[*]}")" --output="${OUT}/summary_%j.out" --wrap="
    export OMP_NUM_THREADS=1
    cd ${PROJECT_ROOT}
    ${PYTHON} scripts/transfer_eval.py --root ${SCRATCH} --sweep ${SWEEP} --timestamp ${TIMESTAMP} --summary"
echo "Submitted ${SHARDS} shards (${JOBS[*]}) and the summary for ${SWEEP} ${TIMESTAMP}"
