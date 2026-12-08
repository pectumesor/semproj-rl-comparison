#!/usr/bin/env bash
# Google Cloud copy of scripts/e3t_random_phase.sh, written by gcloud_scripts/convert_euler_scripts.sh: edit the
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

# E3T rerun of C64 with a random telling phase (plan: "C64 timing check"). With the tellings on steps 0, 64, 128, ...
# the agents reach the junction 50-79 steps into an episode at L = 32, so the second telling lands at the decision
# and C64 doesn't test memory. Here each episode's first telling falls at a uniform step in 0..63, then every 64
# steps, so the last telling before the choice is anywhere from 0 to 63 steps old. Same room, settings, backbones
# and seeds as E3T; the junction latch keeps E3T's version, so the 90 other E3T runs stay the reference.
# To rerun only the diagnostics on a finished sweep: bash gcloud_scripts/e3t_random_phase.sh <timestamp>
GROUP_NAME="e3_twin_rooms"
SEEDS=(100 101 102 103 104)       # stage-2 seed set, the same as E3T
L=${E3T_L:-32}
CUE_INTERVAL=64
JUNCTION_SHAPING=1.0
MLP_LR=1e-4
RECURRENT_LR=3e-4
GOAL_RADIUS=16
GAMMA=0.999
DIAGNOSTIC_EPISODES=1000
# A timestamp argument skips training and only runs the diagnostics on that sweep
DIAGNOSE_ONLY=${1:-}
NOW=${DIAGNOSE_ONLY:-$(date +"%Y%m%d_%H%M%S")}
STORAGE=${SCRATCH}/${GROUP_NAME}
EPISODE_LENGTH=$(( 2 * L + 256 ))

# Keep W&B and Hydra off the home folder's file quota
export WANDB_DIR=${STORAGE}/wandb
export WANDB_CACHE_DIR=${STORAGE}/wandb/cache
export WANDB_DATA_DIR=${STORAGE}/wandb/data
mkdir -p "${WANDB_DIR}" "${WANDB_CACHE_DIR}" "${WANDB_DATA_DIR}"

join() { local IFS=","; echo "$*"; }

# E3T's setting with the C64 telling at a random phase, shared by training and diagnostics
twin_rooms() {
    echo env.room_path="rooms/twin_rooms_L${L}.json" env.goal_mode=regions env.colour_mode=off \
        env.goal_radius="${GOAL_RADIUS}" env.gamma="${GAMMA}" env.junction_shaping="${JUNCTION_SHAPING}" \
        algorithm.max_steps="${EPISODE_LENGTH}" env.information.reserve_info_slots=true \
        env.information.cue_info=every env.information.cue_interval="${CUE_INTERVAL}" \
        env.information.cue_phase=random
}

BACKBONES=(
    "mlp|backbone=mlp_backbone algorithm.lr=${MLP_LR}"
    "fs16|backbone=mlp_backbone algorithm.lr=${MLP_LR} observation.frame_stack.enabled=true observation.frame_stack.size=16 hydra.launcher.mem_per_cpu=4G"
    "lstm16|backbone=lstm_backbone algorithm.lr=${RECURRENT_LR} backbone.bptt_window_size=16 algorithm.minibatch_size=64"
)

run() {
    local name=$1; shift
    python scripts/train.py --multirun \
        hydra/launcher=gcloud \
        hydra.sweep.dir="${STORAGE}/multirun/${NOW}/C${CUE_INTERVAL}r_${name}" \
        hydra.launcher.submitit_folder="${STORAGE}/logs/%j" \
        hydra.launcher.timeout_min=1440 \
        $(twin_rooms) \
        wandb.group="${GROUP_NAME}" \
        seed="$(join "${SEEDS[@]}")" \
        storage="${STORAGE}" \
        timestamp="${NOW}" \
        "$@" \
        || echo "Some training jobs failed, diagnosing the seeds that finished" >&2
}

diagnose() {
    local name=$1; shift
    python scripts/e2_diagnostics.py --multirun \
        hydra/launcher=gcloud \
        hydra.sweep.dir="${STORAGE}/multirun/${NOW}/diagnose_C${CUE_INTERVAL}r_${name}" \
        hydra.launcher.submitit_folder="${STORAGE}/logs/%j" \
        hydra.launcher.timeout_min=120 \
        $(twin_rooms) \
        +diagnostics.n_episodes="${DIAGNOSTIC_EPISODES}" \
        storage="${STORAGE}" \
        timestamp="${NOW}" \
        "$@" \
        || echo "Some diagnostics jobs failed" >&2
}

cd "${PROJECT_ROOT}"
python scripts/generate_twin_rooms.py --L "${L}"

if [[ -z "${DIAGNOSE_ONLY}" ]]; then
    for backbone in "${BACKBONES[@]}"; do
        run "${backbone%%|*}" ${backbone#*|} &
    done
    wait
fi
for backbone in "${BACKBONES[@]}"; do
    diagnose "${backbone%%|*}" ${backbone#*|} &
done
wait

# No seed_stats or figure here: the other E3T conditions live under E3T's timestamp, compare against them by hand
python scripts/evaluate_metrics.py \
    wandb.group="${GROUP_NAME}" \
    storage="${STORAGE}" \
    timestamp="${NOW}" \
    hydra.run.dir="${STORAGE}/hydra" \
    hydra.output_subdir=null
