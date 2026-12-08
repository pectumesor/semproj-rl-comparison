#!/usr/bin/env bash
# Google Cloud copy of scripts/e4_bptt_confirm.sh, written by gcloud_scripts/convert_euler_scripts.sh: edit the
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

# BPTT windows 64 and 256 at equal updates on Stage 2's seeds (plan: "BPTT windows at equal updates"). The pilot
# (gcloud_scripts/e4_lstm_updates.sh) kept the LSTM's 3e-4 at every window, and a minibatch of 1024 / window envs gives
# 128 updates of 1024 samples, as Stage 2's window 16 (64 envs) already has. Same settings as Stage 2's unmasked
# LSTM (Stage 1's MLP encoder, no collision penalty), storage and timestamp, so e4_promotion.py ranks the mb levels
# next to Stage 2's fixed-minibatch windows:
#   sbatch -A active-grace-5160 -p cpun4s80 ... gcloud_scripts/e4_bptt_confirm.sh
GROUP_NAME=e4_stage2
STORAGE=${SCRATCH}/${GROUP_NAME}
NOW=20261104133601
GOAL_RADIUS=16
LSTM_LR=3e-4

# Keep W&B and Hydra off the home folder's file quota
export WANDB_DIR=${STORAGE}/wandb
export WANDB_CACHE_DIR=${STORAGE}/wandb/cache
export WANDB_DATA_DIR=${STORAGE}/wandb/data
mkdir -p "${WANDB_DIR}" "${WANDB_CACHE_DIR}" "${WANDB_DATA_DIR}"

run() {
    local window=$1 minibatch=$2 timeout=$3
    python scripts/train.py --multirun \
        hydra/launcher=gcloud \
        hydra.sweep.dir="${STORAGE}/multirun/bptt_confirm_${window}" \
        hydra.launcher.submitit_folder="${STORAGE}/logs/%j" \
        hydra.launcher.timeout_min="${timeout}" \
        env.room_path=rooms/medium_maze.json,rooms/hard_maze.json \
        env.goal_radius="${GOAL_RADIUS}" \
        env.colour_mode=off \
        env.goal_mode=random \
        algorithm.max_steps=4096 \
        algorithm.lr="${LSTM_LR}" \
        wandb.group="${GROUP_NAME}" \
        seed=100,101,102,103,104 \
        storage="${STORAGE}" \
        timestamp="${NOW}" \
        env.gamma=0.999 \
        observation=mlp_observation \
        env.fov=180 \
        env.collision_penalty=0.0 \
        backbone=lstm_backbone \
        head.auxiliary_head.enabled=false \
        backbone.bptt_window_size="${window}" \
        algorithm.minibatch_size="${minibatch}" \
        || echo "Some training jobs failed, plotting the seeds that finished" >&2
}

cd "${PROJECT_ROOT}"
run 64 16 1440 &
# Window 256 with 4 envs per minibatch costs about 7x the update time of window 16, on a slow node 24 h can be too short,
# and a killed run saves no auc.npy
run 256 4 2880 &
wait

python scripts/evaluate_metrics.py \
    wandb.group="${GROUP_NAME}" \
    storage="${STORAGE}" \
    timestamp="${NOW}" \
    hydra.run.dir="${STORAGE}/hydra" \
    hydra.output_subdir=null
