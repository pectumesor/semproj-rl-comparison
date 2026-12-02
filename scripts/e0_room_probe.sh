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

# E0 room probe: which rooms still separate configs under the base config (colour off, random goal)?
# The pilot found two_room and four_room saturate (padded AUC >= 0.92 for every config), so E4 Stage 1
# needs rooms that don't. One seed of the pilot's best MLP and LSTM per candidate room: a room is usable
# for screening if neither saturates (AUC well below 0.9) and not both are stuck at 0.
GROUP_NAME="e0_room_probe"
SEEDS=(0)
GOAL_RADIUS=16
NOW=$(date +"%Y%m%d_%H%M%S")
STORAGE=${SCRATCH}/${GROUP_NAME}

join() { local IFS=","; echo "$*"; }

# One multirun per tier and backbone: the learning rate is the pilot's pick per backbone
run_tier() {
    local rooms=$1 episode_length=$2 gamma=$3 backbone=$4 lr=$5
    python scripts/train.py --multirun \
        hydra/launcher=euler \
        hydra.launcher.submitit_folder="${STORAGE}/logs/%j" \
        hydra.launcher.timeout_min=240 \
        env.room_path="${rooms}" \
        env.goal_radius="${GOAL_RADIUS}" \
        env.colour_mode=off \
        env.goal_mode=random \
        env.gamma="${gamma}" \
        algorithm.max_steps="${episode_length}" \
        algorithm.lr="${lr}" \
        backbone="${backbone}" \
        wandb.group="${GROUP_NAME}" \
        seed="$(join "${SEEDS[@]}")" \
        storage="${STORAGE}" \
        timestamp="${NOW}" \
        || echo "Some training jobs failed, plotting the seeds that finished" >&2
}

SHORT_ROOMS=("rooms/T_maze_room.json" "rooms/I_maze_room.json")
LONG_ROOMS=("rooms/cross_room.json" "rooms/C_maze.json" "rooms/hard_maze.json")

cd "${PROJECT_ROOT}"
run_tier "$(join "${SHORT_ROOMS[@]}")" 512 0.99 mlp_backbone 1e-4 &
run_tier "$(join "${SHORT_ROOMS[@]}")" 512 0.99 lstm_backbone 3e-4 &
run_tier "$(join "${LONG_ROOMS[@]}")" 4096 0.999 mlp_backbone 1e-4 &
run_tier "$(join "${LONG_ROOMS[@]}")" 4096 0.999 lstm_backbone 3e-4 &
wait

python scripts/evaluate_metrics.py \
    wandb.group="${GROUP_NAME}" \
    storage="${STORAGE}" \
    timestamp="${NOW}"
