#!/usr/bin/env bash
# Google Cloud copy of scripts/e3_information.sh, written by gcloud_scripts/convert_euler_scripts.sh: edit the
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

# E3 information sources ("be told"): goal and position information vs memory.
# Goal random per episode in every condition, colour off. reserve_info_slots keeps the input size
# the same in every condition (unused slots are zeros), so only the information changes.
# GRU only runs where LSTM's IQM is below the leader's with non-overlapping CIs (trigger rule).
GROUP_NAME="e3_information"
SEEDS=(100 101 102 103 104)       # stage-2 seed set: screening seeds 0-2 never appear in reported results
# Learning rate per backbone from the E0 pilot (medium_maze AUC), the same as E4
BACKBONES=("mlp_backbone 1e-4" "lstm_backbone 3e-4")
GOAL_RADIUS=16
NOW=$(date +"%Y%m%d_%H%M%S")
STORAGE=${SCRATCH}/${GROUP_NAME}

# Keep W&B and Hydra off the home folder's file quota
export WANDB_DIR=${STORAGE}/wandb
export WANDB_CACHE_DIR=${STORAGE}/wandb/cache
export WANDB_DATA_DIR=${STORAGE}/wandb/data
mkdir -p "${WANDB_DIR}" "${WANDB_CACHE_DIR}" "${WANDB_DATA_DIR}"

# Every multirun is a Hydra process waiting on the launcher's 4G: at most this many at once
MAX_MULTIRUNS=6
throttle() { while (( $(jobs -rp | wc -l) >= MAX_MULTIRUNS )); do wait -n || true; done; }

# Conditions as "goal_info position_info goal_grid"
CONDITIONS=(
    "none none false"                 # I0  nothing extra
    "oracle none false"               # G1  oracle goal ray every step (through walls)
    "last_seen_updated none false"    # G2a last sighting, updated by odometry
    "last_seen_frozen none false"     # G2b last sighting, frozen as it looked then
    "none xy false"                   # P1  raw (x, y)
    "none rff false"                  # P2  random Fourier features (same size as the grid code)
    "none grid false"                 # P3  hand-crafted hexagonal grid code
    "none noisy_grid false"           # P4  grid code of a noisy path-integrated position
    "none grid true"                  # P5  grid code of agent and goal (Banino-style vector navigation)
)

join() { local IFS=","; echo "$*"; }

run() {
    local room=$1 episode_length=$2 gamma=$3 goal_info=$4 position_info=$5 goal_grid=$6 backbone=$7 lr=$8
    python scripts/train.py --multirun \
        hydra/launcher=gcloud \
        hydra.sweep.dir="${STORAGE}/multirun/${NOW}/$(basename "${room}" .json)_${goal_info}_${position_info}_${goal_grid}_${backbone}" \
        hydra.launcher.submitit_folder="${STORAGE}/logs/%j" \
        hydra.launcher.timeout_min=1440 \
        env.room_path="${room}" \
        env.goal_radius="${GOAL_RADIUS}" \
        env.colour_mode=off \
        env.goal_mode=random \
        env.information.reserve_info_slots=true \
        env.information.goal_info="${goal_info}" \
        env.information.position_info="${position_info}" \
        env.information.goal_grid="${goal_grid}" \
        env.gamma="${gamma}" \
        algorithm.max_steps="${episode_length}" \
        backbone="${backbone}" \
        algorithm.lr="${lr}" \
        wandb.group="${GROUP_NAME}" \
        seed="$(join "${SEEDS[@]}")" \
        storage="${STORAGE}" \
        timestamp="${NOW}" \
        || echo "Some training jobs failed, plotting the seeds that finished" >&2
}

cd "${PROJECT_ROOT}"
for condition in "${CONDITIONS[@]}"; do
    read -r goal_info position_info goal_grid <<< "${condition}"
    for entry in "${BACKBONES[@]}"; do
        read -r backbone lr <<< "${entry}"
        throttle; run "rooms/four_room.json" 512 0.99 "${goal_info}" "${position_info}" "${goal_grid}" "${backbone}" "${lr}" &   # open layout
        throttle; run "rooms/C_maze.json" 4096 0.999 "${goal_info}" "${position_info}" "${goal_grid}" "${backbone}" "${lr}" &    # dead ends
    done
done
wait

python scripts/evaluate_metrics.py \
    wandb.group="${GROUP_NAME}" \
    storage="${STORAGE}" \
    timestamp="${NOW}" \
    hydra.run.dir="${STORAGE}/hydra" \
    hydra.output_subdir=null

# Seed-level statistics for the paper: MLP vs LSTM within every information condition (the memory gain of the condition)
python scripts/seed_stats.py \
    wandb.group="${GROUP_NAME}" \
    storage="${STORAGE}" \
    timestamp="${NOW}" \
    hydra.run.dir="${STORAGE}/hydra" \
    hydra.output_subdir=null \
    +stats.vary=backbone \
    +stats.reference=mlp

# Figure 4: AUC per information condition and backbone, memory gain row
python scripts/paper_figures.py \
    wandb.group="${GROUP_NAME}" \
    storage="${STORAGE}" \
    timestamp="${NOW}" \
    hydra.run.dir="${STORAGE}/hydra" \
    hydra.output_subdir=null \
    +figure.name=e3
