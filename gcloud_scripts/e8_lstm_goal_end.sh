#!/usr/bin/env bash
# Google Cloud copy of scripts/e8_lstm_goal_end.sh, written by gcloud_scripts/convert_euler_scripts.sh: edit the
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

# E8 goal-end test for the LSTM collapse (report: reports/E8 LSTM training failure.md, section 4, "Does the respawn
# protocol saturate the recurrent state?"). Nov 27, user: "can it be that this setup im trying, of letting the agents
# chase goals and only resetting at the end of the episode is saturating the recurrent state? LSTM seemed to be
# learning well before, just slower than MLP" -> "Yes, launch it". One LSTM run with the reference probe run's exact
# settings (gcloud_scripts/e8_lstm_probe.sh, timestamp 20261126_120403: tanh head, lr 1e-4, no entropy bonus, default init,
# LSTM-BPTT256, seed 0; 0.00-0.06 goals, collapsed by iteration 100), with one change: env.on_goal=end, so the
# episode ends and resets at the goal, as in E1-E4, and the 4096-step cap stays. If this run learns, the multi-goal
# protocol (respawn, reset only after 4096 steps) is the cause, not the LSTM.
# goal_event_slot stays on (always 0 with on_goal=end), so the network is the probe's, input size included. No early
# stopping, as the probe. Cut by the SLURM timeout with n_iterations left at 1000, as the probe's LR schedule.
#   sbatch -A active-grace-5160 -p cpun4s80 --job-name=e8_lstm_goal_end_launcher --time=08:00:00 --ntasks=1 --cpus-per-task=1 --mem-per-cpu=2G \
#       --output=/projects/active-grace-5160/results/semproj/e8_lstm_goal_end/launcher_%j.out gcloud_scripts/e8_lstm_goal_end.sh
GROUP_NAME="e8_lstm_goal_end"
SEEDS=(0)                         # screening seed, as the probe
EPISODE=4096
LR=1e-4
GOAL_RADIUS=16
TIMEOUT=360                       # min, ~520 iterations at 0.69 min per iteration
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

# LAUNCH=direct runs the one training in this job, without the submitit launcher: the launcher's own memory
# doesn't fit under the group cap while other runs hold it (Nov 27, the first try was lost to a NODE_FAIL). Submit
# it with the job's time and memory then, e.g. sbatch -A active-grace-5160 -p cpun4s80 --export=ALL,LAUNCH=direct --time=06:00:00 --mem-per-cpu=3G
if [[ "${LAUNCH:-gcloud}" == direct ]]; then
    export PYTHONUNBUFFERED=1   # stdout to a file is block-buffered: a timeout kill lost every [PPO] line (Nov 28)
    MODE=(hydra.run.dir="${STORAGE}/run/${NOW}/tanh_lstm256")
else
    MODE=(--multirun
        hydra/launcher=gcloud
        hydra.sweep.dir="${STORAGE}/multirun/${NOW}/tanh_lstm256"
        hydra.launcher.submitit_folder="${STORAGE}/logs/%j"
        hydra.launcher.timeout_min="${TIMEOUT}"
        hydra.launcher.mem_per_cpu=4G)
fi

cd "${PROJECT_ROOT}"
python scripts/train.py "${MODE[@]}" \
    backbone=lstm_backbone \
    backbone.bptt_window_size=256 \
    algorithm.minibatch_size=4 \
    algorithm.lr="${LR}" \
    algorithm.entropy_coeff=0 \
    env.action_type=continuous \
    head.action_bound=tanh \
    env.room_path="${MAZE}" \
    env.on_goal=end \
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
    || echo "Some training jobs failed or hit the timeout (expected here)" >&2
