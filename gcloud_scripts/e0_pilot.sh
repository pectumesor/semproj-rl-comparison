#!/usr/bin/env bash
# Google Cloud copy of scripts/e0_pilot.sh, written by gcloud_scripts/convert_euler_scripts.sh: edit the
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

# E0 pilot: one seed per room tier, MLP and LSTM, three learning rates.
# Gives the real hours per run that every later budget scales with, and the learning rate
# per backbone (Andrychowicz et al. tune the learning rate in every theme).
# Base config of the plan: colour off, goal random per episode.
GROUP_NAME="e0_pilot"
SEEDS=(0)
BACKBONE_NN=("mlp_backbone" "lstm_backbone")
LEARNING_RATES=(1e-4 3e-4 1e-3)
COLOUR_MODE=off
GOAL_MODE=random
GOAL_RADIUS=16
# One timestamp for the whole sweep, so every SLURM job writes its seed under the same folder
NOW=$(date +"%Y%m%d_%H%M%S")
STORAGE=${SCRATCH}/${GROUP_NAME}

# Hydra sweeps over comma-separated values: (a b c) -> a,b,c
join() { local IFS=","; echo "$*"; }

# One multirun per room tier: the episode length and gamma are tier properties
run_tier() {
    local rooms=$1 episode_length=$2 gamma=$3
    python scripts/train.py --multirun \
        hydra/launcher=gcloud \
        hydra.launcher.submitit_folder="${STORAGE}/logs/%j" \
        hydra.launcher.timeout_min=720 \
        env.room_path="${rooms}" \
        env.goal_radius="${GOAL_RADIUS}" \
        env.colour_mode="${COLOUR_MODE}" \
        env.goal_mode="${GOAL_MODE}" \
        env.gamma="${gamma}" \
        algorithm.max_steps="${episode_length}" \
        algorithm.lr="$(join "${LEARNING_RATES[@]}")" \
        backbone="$(join "${BACKBONE_NN[@]}")" \
        wandb.group="${GROUP_NAME}" \
        seed="$(join "${SEEDS[@]}")" \
        storage="${STORAGE}" \
        timestamp="${NOW}" \
        || echo "Some training jobs failed, plotting the seeds that finished" >&2
}

cd "${PROJECT_ROOT}"
# Each launcher blocks until its SLURM jobs have finished, so the tiers run side by side.
# A failed job must not stop the seeds that did finish from being plotted below.
run_tier "rooms/two_room.json" 512 0.99 &
run_tier "rooms/four_room.json" 512 0.99 &
run_tier "rooms/medium_maze.json" 4096 0.999 &
wait

# Mean-of-means plot per room and architecture, uploaded to W&B from this node.
# Read the per-run wall clock from the SLURM logs in ${STORAGE}/logs to fill the budget table.
python scripts/evaluate_metrics.py \
    wandb.group="${GROUP_NAME}" \
    storage="${STORAGE}" \
    timestamp="${NOW}"
