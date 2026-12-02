#!/usr/bin/env bash
set -euo pipefail

ETH_USERNAME=eazevedo
PROJECT_NAME=semproj
SCRATCH=/cluster/scratch/${ETH_USERNAME}/${PROJECT_NAME}
VENV=${HOME}/venvs/${PROJECT_NAME}   # uv venv, pinned by requirements.txt (replaced miniforge3, Nov 21)
# Under sbatch the script runs from a copy in /var/spool/slurm, so BASH_SOURCE
# points there; resolve the repo from the submission directory instead.
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    PROJECT_ROOT="$(git -C "${SLURM_SUBMIT_DIR}" rev-parse --show-toplevel)"
else
    PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
fi

# eth_proxy gives the login node outbound internet (needed by pip/wandb).
module load eth_proxy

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
    hydra/launcher=euler \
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
