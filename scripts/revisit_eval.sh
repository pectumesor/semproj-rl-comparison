#!/usr/bin/env bash
# Path metrics for a finished sweep's checkpoints (scripts/revisit_eval.py), no new training: how much of its path
# each agent walks twice, on the goal-reaching episodes and on all of them, and DTW/nDTW/NPL on the goal-reaching CR
# episodes (Nov 22 fix). One sbatch job per shard, then evaluate_metrics.py redraws the sweep's mean-of-means and
# IQM plots. From the repo root on Euler:
#   bash scripts/revisit_eval.sh e1_place_code_audit 20261108114624 6                     # starts now
#   bash scripts/revisit_eval.sh e4_lc_routing 20261120152216 4 "" overwrite              # redo seeds already backfilled
#   bash scripts/revisit_eval.sh e4_lc_routing 20261120152216 8 21857763                  # after that job ends
set -euo pipefail

ETH_USERNAME=eazevedo
PROJECT_NAME=semproj
SCRATCH=/cluster/scratch/${ETH_USERNAME}/${PROJECT_NAME}
VENV=${HOME}/venvs/${PROJECT_NAME}   # uv venv, pinned by requirements.txt (replaced miniforge3, Nov 21)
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
