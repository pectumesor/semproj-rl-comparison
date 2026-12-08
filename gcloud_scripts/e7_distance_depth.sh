#!/usr/bin/env bash
# Google Cloud copy of scripts/e7_distance_depth.sh, written by gcloud_scripts/convert_euler_scripts.sh: edit the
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

# E7: distance in the input and the depth aux loss, on agents that can still see (plan: E7). In E4 the depth aux
# needed the distance channel hidden (otherwise it regresses its own input), and with colour off a masked agent is
# blind: every ray only says "wall". So E4 compared blind with sighted, not "with or without distance", and its
# depth aux had nothing to predict depth from. Here the walls carry a room-local Perlin texture (colour period 200,
# repeating, so no global place code): without distances the agent still sees texture, whose scale across the rays
# changes with distance, like the RGB input of Mirowski et al. 2017, whose depth aux predicts depth from RGB.
#   sighted          distances in, no aux                 (what the distance channel adds = sighted - masked)
#   masked           distances hidden, no aux             (the depth aux's matched reference)
#   masked_depth     distances hidden, depth aux 1.0      (Mirowski: does predicting depth help when it isn't seen?)
# x {MLP, LSTM} backbone, medium_maze, E4 Stage 2's aux-theme settings (MLP encoder, continuous, no collision
# penalty, random goals, gamma 0.999, 4096 steps), seeds 100-104: 30 runs. E4 Stage 2's blind masked runs (colour
# off, same settings and seeds) are the blind reference.
#   sbatch -A active-grace-5160 -p cpun4s80 --job-name=e7_launcher --time=48:00:00 --ntasks=1 --cpus-per-task=1 --mem-per-cpu=4G \
#       --output=/projects/active-grace-5160/results/semproj/e7_distance_depth/launcher_%j.out gcloud_scripts/e7_distance_depth.sh
GROUP_NAME="e7_distance_depth"
SEEDS=(100 101 102 103 104)       # stage-2 seed set, the same as E4 Stage 2's blind references
BACKBONES=("mlp_backbone 1e-4" "lstm_backbone 3e-4")
GOAL_RADIUS=16
NOW=$(date +"%Y%m%d_%H%M%S")
STORAGE=${SCRATCH}/${GROUP_NAME}

# Keep W&B and Hydra off the home folder's file quota
export WANDB_DIR=${STORAGE}/wandb
export WANDB_CACHE_DIR=${STORAGE}/wandb/cache
export WANDB_DATA_DIR=${STORAGE}/wandb/data
mkdir -p "${WANDB_DIR}" "${WANDB_CACHE_DIR}" "${WANDB_DATA_DIR}"

CONDITIONS=(
    "sighted|observation.masked_channels=[] head.auxiliary_head.enabled=false"
    "masked|observation.masked_channels=[3] head.auxiliary_head.enabled=false"
    "masked_depth|observation.masked_channels=[3] head.auxiliary_head.enabled=true head.auxiliary_head.depth_coeff=1.0 head.auxiliary_head.loop_closure_coeff=0.0"
)

join() { local IFS=","; echo "$*"; }

run() {
    local name=$1 backbone=$2 lr=$3; shift 3
    python scripts/train.py --multirun \
        hydra/launcher=gcloud \
        hydra.sweep.dir="${STORAGE}/multirun/${NOW}/${name}_${backbone}" \
        hydra.launcher.submitit_folder="${STORAGE}/logs/%j" \
        hydra.launcher.timeout_min=1440 \
        env.room_path=rooms/medium_maze.json \
        env.goal_radius="${GOAL_RADIUS}" \
        env.colour_mode=room_local \
        env.colour_period=200.0 \
        env.goal_mode=random \
        env.collision_penalty=0.0 \
        env.gamma=0.999 \
        env.fov=180 \
        algorithm.max_steps=4096 \
        observation=mlp_observation \
        backbone="${backbone}" \
        algorithm.lr="${lr}" \
        wandb.group="${GROUP_NAME}" \
        seed="$(join "${SEEDS[@]}")" \
        storage="${STORAGE}" \
        timestamp="${NOW}" \
        "$@" \
        || echo "Some training jobs failed, plotting the seeds that finished" >&2
}

cd "${PROJECT_ROOT}"
for condition in "${CONDITIONS[@]}"; do
    for entry in "${BACKBONES[@]}"; do
        read -r backbone lr <<< "${entry}"
        # shellcheck disable=SC2086
        run "${condition%%|*}" "${backbone}" "${lr}" ${condition#*|} &
    done
done
wait

python scripts/evaluate_metrics.py \
    wandb.group="${GROUP_NAME}" \
    storage="${STORAGE}" \
    timestamp="${NOW}" \
    hydra.run.dir="${STORAGE}/hydra" \
    hydra.output_subdir=null
