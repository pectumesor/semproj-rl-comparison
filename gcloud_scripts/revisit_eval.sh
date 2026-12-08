#!/usr/bin/env bash
# Google Cloud copy of scripts/revisit_eval.sh, written by gcloud_scripts/convert_euler_scripts.sh: edit the
# Euler script and rerun the converter. Times and memory in the comments were measured on Euler.
# Path metrics for a finished sweep's checkpoints (scripts/revisit_eval.py), no new training: how much of its path
# each agent walks twice, on the goal-reaching episodes and on all of them, and DTW/nDTW/NPL on the goal-reaching CR
# episodes (Nov 22 fix). One sbatch job per shard, then evaluate_metrics.py redraws the sweep's mean-of-means and
# IQM plots. From the repo root on the login node:
#   bash gcloud_scripts/revisit_eval.sh e1_place_code_audit 20261108114624 6                     # starts now
#   bash gcloud_scripts/revisit_eval.sh e4_lc_routing 20261120152216 4 "" overwrite              # redo seeds already backfilled
#   bash gcloud_scripts/revisit_eval.sh e4_lc_routing 20261120152216 8 21857763                  # after that job ends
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

SWEEP=${1:-e4_lc_routing}
TIMESTAMP=${2:-20261120152216}
SHARDS=${3:-8}
# Job to wait for (e.g. the sweep's launcher, which ends after its last training job and its evaluate_metrics.py)
AFTER=${4:-}
DEPENDENCY=${AFTER:+--dependency=afterany:${AFTER}}
# "overwrite": also redo seeds that already have revisit values (scored before the DTW/NPL change)
OVERWRITE=${5:+--overwrite}
PYTHON=${VENV}/bin/python   # uv's standalone python: no LD_LIBRARY_PATH needed, unlike conda's
OUT=${SCRATCH}/${SWEEP}/revisit_logs
mkdir -p "${OUT}"

# The venv's python directly, no activate inside --wrap (conda's left the jobs on the system python, Nov 19)
JOBS=()
for ((shard = 0; shard < SHARDS; shard++)); do
    JOBS+=("$(sbatch --parsable ${DEPENDENCY} --job-name="revisit_${SWEEP}_${shard}" --time=24:00:00 --ntasks=1 \
        --cpus-per-task=1 --mem-per-cpu=4G --output="${OUT}/shard_${shard}_%j.out" --wrap="
        export OMP_NUM_THREADS=1 SDL_VIDEODRIVER=dummy WANDB_MODE=disabled
        cd ${PROJECT_ROOT}
        ${PYTHON} scripts/revisit_eval.py --root ${SCRATCH} --sweep ${SWEEP} --timestamp ${TIMESTAMP} \
            --shard ${shard}/${SHARDS} ${OVERWRITE}")")
done
# W&B on scratch, as in the sweep scripts, so the plots' run stays off the home folder's file quota
sbatch --job-name="revisit_${SWEEP}_plots" --time=02:00:00 --ntasks=1 --cpus-per-task=1 --mem-per-cpu=4G \
    --dependency="afterany:$(IFS=:; echo "${JOBS[*]}")" --output="${OUT}/plots_%j.out" --wrap="
    export OMP_NUM_THREADS=1 WANDB_DIR=${SCRATCH}/${SWEEP}/wandb WANDB_CACHE_DIR=${SCRATCH}/${SWEEP}/wandb/cache \
        WANDB_DATA_DIR=${SCRATCH}/${SWEEP}/wandb/data
    cd ${PROJECT_ROOT}
    ${PYTHON} scripts/evaluate_metrics.py wandb.group=${SWEEP} storage=${SCRATCH}/${SWEEP} timestamp=${TIMESTAMP} \
        hydra.run.dir=${SCRATCH}/${SWEEP}/hydra hydra.output_subdir=null"
echo "Submitted ${SHARDS} shards (${JOBS[*]}) and the plots for ${SWEEP} ${TIMESTAMP}"
