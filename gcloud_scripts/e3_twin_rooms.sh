#!/usr/bin/env bash
# Google Cloud copy of scripts/e3_twin_rooms.sh, written by gcloud_scripts/convert_euler_scripts.sh: edit the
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

# E3T, told or remembered (plan: "E3T"): E2's shaped twin rooms at one corridor length, where the agent is told
# the cue every N steps (C1, C4, C16, C64), never (I0), or told the goal (G1) or its position (P1) instead.
# MLP, FS16 and LSTM-BPTT16: the tellings cross FS16's window, E2 already covers the other backbones.
# Every condition reserves the same information slots, cue slot included, so all share one input size.
# After training, scripts/e2_diagnostics.py runs on every config. To rerun only the diagnostics on a finished
# sweep: bash gcloud_scripts/e3_twin_rooms.sh <timestamp>
GROUP_NAME="e3_twin_rooms"
SEEDS=(100 101 102 103 104)       # stage-2 seed set: screening seeds 0-2 never appear in reported results
# L = 64 unless E2 shows LSTM-BPTT16 solving fewer than 4 of 5 seeds there, then L = 32 (plan: "E3T")
L=${E3T_L:-64}
CUE_INTERVALS=(1 4 16 64)
JUNCTION_SHAPING=1.0
# Learning rates as in E2: the frame stack takes the MLP's
MLP_LR=1e-4
RECURRENT_LR=3e-4
GOAL_RADIUS=16
GAMMA=0.999
# Per condition and seed: at 1000 the 95% interval of a rate near 0.5 is about +-0.03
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

# Every multirun is a Hydra process waiting on the launcher's 4G: at most this many at once
MAX_MULTIRUNS=6
throttle() { while (( $(jobs -rp | wc -l) >= MAX_MULTIRUNS )); do wait -n || true; done; }

join() { local IFS=","; echo "$*"; }

# The E2 setting shared by training and diagnostics
twin_rooms() {
    echo env.room_path="rooms/twin_rooms_L${L}.json" env.goal_mode=regions env.colour_mode=off \
        env.goal_radius="${GOAL_RADIUS}" env.gamma="${GAMMA}" env.junction_shaping="${JUNCTION_SHAPING}" \
        algorithm.max_steps="${EPISODE_LENGTH}" env.information.reserve_info_slots=true
}

run() {
    local name=$1; shift
    python scripts/train.py --multirun \
        hydra/launcher=gcloud \
        hydra.sweep.dir="${STORAGE}/multirun/${NOW}/${name}" \
        hydra.launcher.submitit_folder="${STORAGE}/logs/%j" \
        hydra.launcher.timeout_min=1440 \
        $(twin_rooms) \
        wandb.group="${GROUP_NAME}" \
        seed="$(join "${SEEDS[@]}")" \
        storage="${STORAGE}" \
        timestamp="${NOW}" \
        "$@" \
        || echo "Some training jobs failed, plotting the seeds that finished" >&2
}

# One diagnostics job per config, it loops over the config's seeds itself
diagnose() {
    local name=$1; shift
    python scripts/e2_diagnostics.py --multirun \
        hydra/launcher=gcloud \
        hydra.sweep.dir="${STORAGE}/multirun/${NOW}/diagnose_${name}" \
        hydra.launcher.submitit_folder="${STORAGE}/logs/%j" \
        hydra.launcher.timeout_min=120 \
        $(twin_rooms) \
        +diagnostics.n_episodes="${DIAGNOSTIC_EPISODES}" \
        storage="${STORAGE}" \
        timestamp="${NOW}" \
        "$@" \
        || echo "Some diagnostics jobs failed" >&2
}

# backbone name -> its overrides; 16 stacked frames need about 1.1 GB of rollout buffer, more than the default 2G
BACKBONES=(
    "mlp|backbone=mlp_backbone algorithm.lr=${MLP_LR}"
    "fs16|backbone=mlp_backbone algorithm.lr=${MLP_LR} observation.frame_stack.enabled=true observation.frame_stack.size=16 hydra.launcher.mem_per_cpu=4G"
    "lstm16|backbone=lstm_backbone algorithm.lr=${RECURRENT_LR} backbone.bptt_window_size=16 algorithm.minibatch_size=64"
)
# condition name -> its information overrides (C<N> share one multirun over the intervals)
CONDITIONS=(
    "cue|env.information.cue_info=every env.information.cue_interval=$(join "${CUE_INTERVALS[@]}")"
    "I0|env.information.cue_info=reserved"
    "G1|env.information.cue_info=reserved env.information.goal_info=oracle"
    "P1|env.information.cue_info=reserved env.information.position_info=xy"
)

# step runs or diagnoses every condition x backbone
for_all() {
    local step=$1
    for backbone in "${BACKBONES[@]}"; do
        for condition in "${CONDITIONS[@]}"; do
            throttle; "${step}" "${condition%%|*}_${backbone%%|*}" ${condition#*|} ${backbone#*|} &
        done
    done
    wait
}

cd "${PROJECT_ROOT}"
python scripts/generate_twin_rooms.py --L "${L}"

if [[ -z "${DIAGNOSE_ONLY}" ]]; then
    for_all run
fi
# The diagnostics jobs don't need the training memory: the frame stack's 4G override is harmless there
for_all diagnose

python scripts/evaluate_metrics.py \
    wandb.group="${GROUP_NAME}" \
    storage="${STORAGE}" \
    timestamp="${NOW}" \
    hydra.run.dir="${STORAGE}/hydra" \
    hydra.output_subdir=null

# Seed-level statistics for the paper: the LSTM against the MLP in every condition
python scripts/seed_stats.py \
    wandb.group="${GROUP_NAME}" \
    storage="${STORAGE}" \
    timestamp="${NOW}" \
    hydra.run.dir="${STORAGE}/hydra" \
    hydra.output_subdir=null \
    +stats.vary=backbone \
    +stats.reference=mlp

# Success vs telling interval and the diagnostics table
python scripts/paper_figures.py \
    wandb.group="${GROUP_NAME}" \
    storage="${STORAGE}" \
    timestamp="${NOW}" \
    hydra.run.dir="${STORAGE}/hydra" \
    hydra.output_subdir=null \
    +figure.name=e3t
