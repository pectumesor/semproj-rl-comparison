#!/usr/bin/env bash
# Google Cloud copy of scripts/e6_transfer.sh, written by gcloud_scripts/convert_euler_scripts.sh: edit the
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

# E6 transfer (supervisor's points 2 and 3, plan: E6): train on procedural mazes and test zero-shot on held-out ones and
# on the hand-made rooms, with and without the goal told. Every run trains on the 16 layouts in rooms/procgen/train_*
# (one per env, redrawn every episode) or, as the single-layout control, on train_00 alone; after training, train.py
# scores best.pt on the 8 held-out layouts and 4 hand-made rooms with the training sensor (env.transfer.rooms).
# Settings as E3: random goals, colour off (no Perlin place code), reserve_info_slots so every condition has the
# same input size. The sensor range is fixed at 1000 units, so a distance means the same in every room
#   sbatch -A active-grace-5160 -p cpun4s80 --job-name=e6_transfer_launcher --time=48:00:00 --ntasks=1 --cpus-per-task=1 --mem-per-cpu=4G \
#       --output=/projects/active-grace-5160/results/semproj/e6_transfer/launcher_%j.out gcloud_scripts/e6_transfer.sh
GROUP_NAME="e6_transfer"
SEEDS=(100 101 102 103 104)       # stage-2 seed set
BACKBONES=("mlp_backbone 1e-4" "lstm_backbone 3e-4")   # E0 learning rates, as E3 and E4
GOAL_RADIUS=16
NOW=$(date +"%Y%m%d_%H%M%S")
STORAGE=${SCRATCH}/${GROUP_NAME}

# Keep W&B and Hydra off the home folder's file quota
export WANDB_DIR=${STORAGE}/wandb
export WANDB_CACHE_DIR=${STORAGE}/wandb/cache
export WANDB_DATA_DIR=${STORAGE}/wandb/data
mkdir -p "${WANDB_DIR}" "${WANDB_CACHE_DIR}" "${WANDB_DATA_DIR}"

MAX_MULTIRUNS=6
throttle() { while (( $(jobs -rp | wc -l) >= MAX_MULTIRUNS )); do wait -n || true; done; }

# What the agent is told, as "label goal_info position_info goal_grid"
CONDITIONS=(
    "none none none false"             # nothing: the goal is only seen when a ray hits it
    "oracle oracle none false"         # goal vector (distance, bearing) every step, through walls
    "grid none grid true"              # grid codes of the agent's and the goal's position (Banino-style)
)
# Layouts trained on: "label room_set" (none = room_path alone)
LAYOUTS=(
    "16 rooms/procgen/train_*.json"
    "1 none"
)
TARGETS="[$(cd "${PROJECT_ROOT}" && ls rooms/procgen/test_*.json | paste -sd, -),rooms/four_room.json,rooms/C_maze.json,rooms/medium_maze.json,rooms/hard_maze.json]"

join() { local IFS=","; echo "$*"; }

run() {
    local layouts=$1 room_set=$2 goal_info=$3 position_info=$4 goal_grid=$5 backbone=$6 lr=$7 label=$8
    local set_override=()
    [[ "${room_set}" != "none" ]] && set_override=("env.room_set=${room_set}")
    python scripts/train.py --multirun \
        hydra/launcher=gcloud \
        hydra.sweep.dir="${STORAGE}/multirun/${NOW}/layouts${layouts}_${label}_${backbone}" \
        hydra.launcher.submitit_folder="${STORAGE}/logs/%j" \
        hydra.launcher.timeout_min=1440 \
        env.room_path=rooms/procgen/train_00.json \
        ${set_override[@]+"${set_override[@]}"} \
        env.range_type=fixed \
        env.max_range=1000 \
        "env.transfer.rooms=${TARGETS}" \
        env.transfer.max_steps=4096 \
        env.goal_radius="${GOAL_RADIUS}" \
        env.colour_mode=off \
        env.goal_mode=random \
        env.information.reserve_info_slots=true \
        env.information.goal_info="${goal_info}" \
        env.information.position_info="${position_info}" \
        env.information.goal_grid="${goal_grid}" \
        env.gamma=0.999 \
        algorithm.max_steps=2048 \
        backbone="${backbone}" \
        algorithm.lr="${lr}" \
        wandb.group="${GROUP_NAME}" \
        seed="$(join "${SEEDS[@]}")" \
        storage="${STORAGE}" \
        timestamp="${NOW}" \
        || echo "Some training jobs failed, plotting the seeds that finished" >&2
}

cd "${PROJECT_ROOT}"
for layout in "${LAYOUTS[@]}"; do
    read -r layouts room_set <<< "${layout}"
    for condition in "${CONDITIONS[@]}"; do
        read -r label goal_info position_info goal_grid <<< "${condition}"
        # The single-layout control only needs the told / not told contrast
        [[ "${layouts}" == "1" && "${label}" == "grid" ]] && continue
        for entry in "${BACKBONES[@]}"; do
            read -r backbone lr <<< "${entry}"
            throttle; run "${layouts}" "${room_set}" "${goal_info}" "${position_info}" "${goal_grid}" "${backbone}" "${lr}" "${label}" &
        done
    done
done
wait

python scripts/evaluate_metrics.py \
    wandb.group="${GROUP_NAME}" \
    storage="${STORAGE}" \
    timestamp="${NOW}" \
    hydra.run.dir="${STORAGE}/hydra" \
    hydra.output_subdir=null

# Transfer table: CR / SPL per layout count, condition and target room
python scripts/transfer_eval.py --root "${SCRATCH}" --sweep "${GROUP_NAME}" --timestamp "${NOW}" --summary
