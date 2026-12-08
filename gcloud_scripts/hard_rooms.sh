#!/usr/bin/env bash
# Google Cloud copy of scripts/hard_rooms.sh, written by gcloud_scripts/convert_euler_scripts.sh: edit the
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

GROUP_NAME="hard_rooms_v2"
ROOM_PATHS=("rooms/cross_room.json" "rooms/C_maze.json" "rooms/medium_maze.json" "rooms/hard_maze.json")
#SEEDS=(0 1 2 3 4)
SEEDS=(0 4)
OBSERVATION_NN=("mlp_observation" "cnn_observation")
BACKBONE_NN=("lstm_backbone" "mlp_backbone")
AUX_HEAD=False
GOAL_RADIUS=16
GAMMA=0.999
EPISODE_LENGTH=4096
# One timestamp for the whole sweep, so every SLURM job writes its seed under the same folder
NOW=$(date +"%Y%m%d_%H%M%S")
STORAGE=${SCRATCH}/${GROUP_NAME}

# Hydra sweeps over comma-separated values: (a b c) -> a,b,c
join() { local IFS=","; echo "$*"; }

cd "${PROJECT_ROOT}"
# Blocks until every SLURM job has finished. A failed job must not stop the
# seeds that did finish from being plotted below.
# EPISODE_LENGTH=4096 runs take ~30 s/iteration, so 1000 iterations plus the final metrics
# don't fit euler.yaml's 300 min. A timed-out job is killed, not resumed (max_num_timeout=0).
python scripts/train.py --multirun \
    hydra/launcher=gcloud \
    hydra.launcher.submitit_folder="${STORAGE}/logs/%j" \
    hydra.launcher.timeout_min=720 \
    env.room_path="$(join "${ROOM_PATHS[@]}")" \
    env.goal_radius="${GOAL_RADIUS}" \
    wandb.group="${GROUP_NAME}" \
    seed="$(join "${SEEDS[@]}")" \
    observation="$(join "${OBSERVATION_NN[@]}")" \
    backbone="$(join "${BACKBONE_NN[@]}")" \
    head.auxiliary_head.enabled="$(join "${AUX_HEAD[@]}")" \
    env.gamma="${GAMMA}" \
    algorithm.max_steps="${EPISODE_LENGTH}" \
    storage="${STORAGE}" \
    timestamp="${NOW}" \
    || echo "Some training jobs failed, plotting the seeds that finished" >&2

# Mean-of-means plot per room and architecture, uploaded to W&B from this node
python scripts/evaluate_metrics.py \
    wandb.group="${GROUP_NAME}" \
    storage="${STORAGE}" \
    timestamp="${NOW}"
