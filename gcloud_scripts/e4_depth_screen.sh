#!/usr/bin/env bash
# Google Cloud copy of scripts/e4_depth_screen.sh, written by gcloud_scripts/convert_euler_scripts.sh: edit the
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

# Depth levels of the E4 capacity theme, added to Stage 1 after the sweep: every MLP has 2 hidden layers per
# module in all earlier runs, 6 ReLU layers in total. 1 layer per module gives 3; 3 layers per module, with the
# ReLU between modules (module_output_activation), give 11. Stage 1's baseline otherwise, with the same seeds,
# storage and timestamp, so e4_promotion.py ranks these with the other capacity levels:
#   sbatch -A active-grace-5160 -p cpun4s80 ... gcloud_scripts/e4_depth_screen.sh
GROUP_NAME=e4_stage1
STORAGE=${SCRATCH}/${GROUP_NAME}
NOW=20261102095921
GOAL_RADIUS=16
MLP_LR=1e-4
ROOMS=rooms/C_maze.json,rooms/medium_maze.json

run() {
    python scripts/train.py --multirun \
        hydra/launcher=gcloud \
        hydra.launcher.submitit_folder="${STORAGE}/logs/%j" \
        hydra.launcher.timeout_min=720 \
        env.room_path="${ROOMS}" \
        env.goal_radius="${GOAL_RADIUS}" \
        env.colour_mode=off \
        env.goal_mode=random \
        algorithm.max_steps=4096 \
        algorithm.lr="${MLP_LR}" \
        wandb.group="${GROUP_NAME}" \
        seed=0,1,2 \
        storage="${STORAGE}" \
        timestamp="${NOW}" \
        env.gamma=0.999 \
        "$@" \
        || echo "Some training jobs failed, plotting the seeds that finished" >&2
}

depth_overrides() {
    local sizes=$1
    echo "observation.obs_embed_hidden_sizes=${sizes} backbone.backbone_hidden_sizes=${sizes} head.policy_hidden_sizes=${sizes} head.value_hidden_sizes=${sizes}"
}

cd "${PROJECT_ROOT}"
# shellcheck disable=SC2046
run $(depth_overrides "[64]") &
# shellcheck disable=SC2046
run $(depth_overrides "[64,64,64]") module_output_activation=true &
wait

python scripts/evaluate_metrics.py \
    wandb.group="${GROUP_NAME}" \
    storage="${STORAGE}" \
    timestamp="${NOW}"
