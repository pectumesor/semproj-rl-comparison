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

# Depth levels of the E4 capacity theme, added to Stage 1 after the sweep: every MLP has 2 hidden layers per
# module in all earlier runs, 6 ReLU layers in total. 1 layer per module gives 3; 3 layers per module, with the
# ReLU between modules (module_output_activation), give 11. Stage 1's baseline otherwise, with the same seeds,
# storage and timestamp, so e4_promotion.py ranks these with the other capacity levels:
#   sbatch ... scripts/e4_depth_screen.sh
GROUP_NAME=e4_stage1
STORAGE=${SCRATCH}/${GROUP_NAME}
NOW=20261102095921
GOAL_RADIUS=16
MLP_LR=1e-4
ROOMS=rooms/C_maze.json,rooms/medium_maze.json

run() {
    python scripts/train.py --multirun \
        hydra/launcher=euler \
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
