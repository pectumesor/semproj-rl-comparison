#!/usr/bin/env bash
set -euo pipefail

ETH_USERNAME=eazevedo
PROJECT_NAME=semproj
SCRATCH=/cluster/scratch/${ETH_USERNAME}/${PROJECT_NAME}
VENV=${HOME}/venvs/semproj
# Under sbatch the script runs from a copy in /var/spool/slurm, so BASH_SOURCE
# points there; resolve the repo from the submission directory instead.
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    PROJECT_ROOT="$(git -C "${SLURM_SUBMIT_DIR}" rev-parse --show-toplevel)"
else
    PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
fi

# eth_proxy gives the login node outbound internet (needed by pip/wandb).
module load eth_proxy

if [ ! -f "${VENV}/bin/activate" ]; then
    echo "No venv at ${VENV}. Build it first: ${PROJECT_ROOT}/scripts/build_venv.sh" >&2
    exit 1
fi
source "${VENV}/bin/activate"

# Reruns the two CNN encoder FOV 270 medium_maze seeds of E4 Stage 1 with a 24 h limit. Their first rerun
# (scripts/e4_stage1_rerun.sh, 12 h) ran at ~50 s/it on one CPU, which only reaches ~870 of 1000 iterations,
# and a killed run saves no auc.npy. Same overrides, storage and timestamp as the Stage 1 sweep:
#   sbatch --time=36:00:00 ... scripts/e4_stage1_cnn_rerun.sh
GROUP_NAME=e4_stage1
STORAGE=${SCRATCH}/${GROUP_NAME}
NOW=20261102095921
GOAL_RADIUS=16
MLP_LR=1e-4

cd "${PROJECT_ROOT}"
python scripts/train.py --multirun \
    hydra/launcher=euler \
    hydra.launcher.submitit_folder="${STORAGE}/logs/%j" \
    hydra.launcher.timeout_min=1440 \
    env.room_path="rooms/medium_maze.json" \
    env.goal_radius="${GOAL_RADIUS}" \
    env.colour_mode=off \
    env.goal_mode=random \
    algorithm.max_steps=4096 \
    algorithm.lr="${MLP_LR}" \
    wandb.group="${GROUP_NAME}" \
    seed=0,1 \
    storage="${STORAGE}" \
    timestamp="${NOW}" \
    env.gamma=0.999 \
    observation=cnn_observation \
    env.fov=270 \
    || echo "Some training jobs failed, plotting the seeds that finished" >&2

python scripts/evaluate_metrics.py \
    wandb.group="${GROUP_NAME}" \
    storage="${STORAGE}" \
    timestamp="${NOW}"
