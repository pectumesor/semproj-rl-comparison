#!/usr/bin/env bash
# Google Cloud copy of scripts/e8_lstm_ln_clip_seeds.sh, written by gcloud_scripts/convert_euler_scripts.sh: edit the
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

# E8 LayerNorm-LSTM with the clip head, 3 seeds at the full budget (report: reports/E8 LSTM training failure.md,
# section 4, "Update 16:05"). In the clip-head fix probe (gcloud_scripts/e8_lstm_fix_probe_clip.sh, timestamp
# 20261127_114759) only ln_clip learned: it circled at iteration 100, then climbed from iteration ~250 to 1.56 eval
# goals per episode at iteration 275 (best E8 LSTM so far, the MLP reaches 1-12), but one seed only and cut at
# ~390 iterations by its 360-min timeout. Nov 27, user: "Yes, launch 3 seeds".
# The probe's ln_clip settings: backbone.layer_norm=cell, default init, no skip, head.action_bound=clip, lr 1e-4,
# no entropy bonus, LSTM-BPTT256, the E8 settings otherwise (rooms/procgen/hard15x6_00.json, arm A told its
# position, 4096-step episodes, goal event slot, no early stopping). Screening seeds 0-2 (seed 0 repeats the probe
# run, now to the end).
# 1200 min: the probe's ln_clip ran ~0.9 min per iteration, so ~15 h for the 1000 iterations, plus the final scoring,
# whose DTW needs 8G. Under the group memory cap (~32G) the third seed may start later than the first two.
#   sbatch -A active-grace-5160 -p cpun4s80 --job-name=e8_lstm_ln_clip_launcher --time=48:00:00 --ntasks=1 --cpus-per-task=1 --mem-per-cpu=2G \
#       --output=/projects/active-grace-5160/results/semproj/e8_lstm_ln_clip/launcher_%j.out gcloud_scripts/e8_lstm_ln_clip_seeds.sh
GROUP_NAME="e8_lstm_ln_clip"
SEEDS=(0 1 2)                     # screening seed set
EPISODE=4096
LR=1e-4
GOAL_RADIUS=16
TIMEOUT=1200                      # min
NOW=$(date +"%Y%m%d_%H%M%S")
STORAGE=${SCRATCH}/${GROUP_NAME}

# Keep W&B and Hydra off the home folder's file quota
export WANDB_DIR=${STORAGE}/wandb
export WANDB_CACHE_DIR=${STORAGE}/wandb/cache
export WANDB_DATA_DIR=${STORAGE}/wandb/data
mkdir -p "${WANDB_DIR}" "${WANDB_CACHE_DIR}" "${WANDB_DATA_DIR}"

join() { local IFS=","; echo "$*"; }

# The one E8 maze
MAZE="rooms/procgen/hard15x6_00.json"

cd "${PROJECT_ROOT}"
python scripts/train.py --multirun \
    hydra/launcher=gcloud \
    hydra.sweep.dir="${STORAGE}/multirun/${NOW}/ln_clip_lstm256" \
    hydra.launcher.submitit_folder="${STORAGE}/logs/%j" \
    hydra.launcher.timeout_min="${TIMEOUT}" \
    hydra.launcher.mem_per_cpu=8G \
    backbone=lstm_backbone \
    backbone.bptt_window_size=256 \
    algorithm.minibatch_size=4 \
    algorithm.lr="${LR}" \
    algorithm.entropy_coeff=0 \
    env.action_type=continuous \
    head.action_bound=clip \
    backbone.layer_norm=cell \
    env.room_path="${MAZE}" \
    env.on_goal=respawn \
    env.information.goal_event_slot=true \
    algorithm.early_stopping.enabled=false \
    env.range_type=fixed \
    env.max_range=1000 \
    env.goal_radius="${GOAL_RADIUS}" \
    env.colour_mode=off \
    env.goal_mode=random \
    env.information.reserve_info_slots=true \
    env.information.goal_info=none \
    env.information.position_info=grid \
    env.gamma=0.999 \
    algorithm.max_steps="${EPISODE}" \
    wandb.group="${GROUP_NAME}" \
    seed="$(join "${SEEDS[@]}")" \
    storage="${STORAGE}" \
    timestamp="${NOW}" \
    || echo "Some training jobs failed or hit the timeout" >&2
