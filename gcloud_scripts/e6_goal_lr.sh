#!/usr/bin/env bash
# Google Cloud copy of scripts/e6_goal_lr.sh, written by gcloud_scripts/convert_euler_scripts.sh: edit the
# Euler script and rerun the converter. Times and memory in the comments were measured on Euler.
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
# Under sbatch the script runs from a copy in /var/spool/slurm, so BASH_SOURCE
# points there; resolve the repo from the submission directory instead.
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    PROJECT_ROOT="$(git -C "${SLURM_SUBMIT_DIR}" rev-parse --show-toplevel)"
else
    PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
fi


if [ ! -x "${VENV}/bin/python" ]; then
    echo "No venv at ${VENV}. Create it with uv first:" >&2
    echo "  uv venv --python 3.11 ${VENV}" >&2
    echo "  uv pip install --python ${VENV}/bin/python --no-deps -r ${PROJECT_ROOT}/requirements.txt" >&2
    exit 1
fi
# The submitit jobs run the launcher's sys.executable, i.e. this venv's python
set +u
source "${VENV}/bin/activate"
set -u

# E6 learning-rate check (plan: E6, "Why the goal vector hurts", Nov 23): 3 of 5 seeds of the one-maze LSTM told the
# goal vector stall in training (AUC 0.29-0.67, every seed told nothing reaches 0.92-0.98), and those seeds transfer
# worst. The LSTM trains at 3e-4, the MLP (which doesn't stall) at 1e-4, so the learning rate is a candidate. Same
# run as e6_transfer.sh's "1 maze, goal vector, LSTM" except lr 1e-4; the storage name differs only in lr:0.0001.
# If no seed stalls, the goal vector's cost is a training fragility at 3e-4, not a property of the condition.
# The targets add the harder loop-free tier (rooms/procgen/perfect15x6_*), which the other E6 runs get from
# gcloud_scripts/e6_transfer_eval.sh.
#   sbatch -A active-grace-5160 -p cpun4s80 --job-name=e6_goal_lr_launcher --time=24:00:00 --ntasks=1 --cpus-per-task=1 --mem-per-cpu=4G \
#       --output=/projects/active-grace-5160/results/semproj/e6_transfer/launcher_goal_lr_%j.out gcloud_scripts/e6_goal_lr.sh
GROUP_NAME="e6_transfer"
SEEDS=(100 101 102 103 104)       # stage-2 seed set, as the 3e-4 runs it is compared with
LR=1e-4
GOAL_RADIUS=16
NOW=$(date +"%Y%m%d_%H%M%S")
STORAGE=${SCRATCH}/${GROUP_NAME}

# Keep W&B and Hydra off the home folder's file quota
export WANDB_DIR=${STORAGE}/wandb
export WANDB_CACHE_DIR=${STORAGE}/wandb/cache
export WANDB_DATA_DIR=${STORAGE}/wandb/data
mkdir -p "${WANDB_DIR}" "${WANDB_CACHE_DIR}" "${WANDB_DATA_DIR}"

TARGETS="[$(cd "${PROJECT_ROOT}" && ls rooms/procgen/test_*.json rooms/procgen/perfect15x6_*.json | paste -sd, -),rooms/four_room.json,rooms/C_maze.json,rooms/medium_maze.json,rooms/hard_maze.json]"

join() { local IFS=","; echo "$*"; }

cd "${PROJECT_ROOT}"
python scripts/train.py --multirun \
    hydra/launcher=gcloud \
    hydra.sweep.dir="${STORAGE}/multirun/${NOW}/layouts1_oracle_lstm_backbone_lr${LR}" \
    hydra.launcher.submitit_folder="${STORAGE}/logs/%j" \
    hydra.launcher.timeout_min=1440 \
    env.room_path=rooms/procgen/train_00.json \
    env.range_type=fixed \
    env.max_range=1000 \
    "env.transfer.rooms=${TARGETS}" \
    env.transfer.max_steps=4096 \
    env.goal_radius="${GOAL_RADIUS}" \
    env.colour_mode=off \
    env.goal_mode=random \
    env.information.reserve_info_slots=true \
    env.information.goal_info=oracle \
    env.information.position_info=none \
    env.information.goal_grid=false \
    env.gamma=0.999 \
    algorithm.max_steps=2048 \
    backbone=lstm_backbone \
    algorithm.lr="${LR}" \
    wandb.group="${GROUP_NAME}" \
    seed="$(join "${SEEDS[@]}")" \
    storage="${STORAGE}" \
    timestamp="${NOW}" \
    || echo "Some training jobs failed, plotting the seeds that finished" >&2

python scripts/evaluate_metrics.py \
    wandb.group="${GROUP_NAME}" \
    storage="${STORAGE}" \
    timestamp="${NOW}" \
    hydra.run.dir="${STORAGE}/hydra" \
    hydra.output_subdir=null

# Transfer table of this timestamp
python scripts/transfer_eval.py --root "${SCRATCH}" --sweep "${GROUP_NAME}" --timestamp "${NOW}" --summary
echo "Compare with e6_transfer 20261121_183614, train_00 / lstm | ginfo=oracle at lr 3e-4"
