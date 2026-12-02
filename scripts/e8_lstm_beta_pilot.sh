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

# E8 medium_maze pilot's told-nothing LSTM with the Beta head (report: reports/E8 LSTM training failure.md, section 4,
# "medium_maze pilot"). With the clip head that run (scripts/e8_multi_goal.sh, timestamp 20261129_104259, arm A told
# nothing, LSTM-BPTT64) reached 10.84 eval goals per episode at iteration ~375, the best of the pilot, then fell to
# ~0.1 within 25 iterations: its raw speed mean drifted below the env clamp at 0 (48% of steps at iteration 400, 66%
# at 500), where every raw speed acts the same and the env gives the mean no gradient. The Beta head's support is the
# action box, so its mean can't leave it. Nov 29, user: "Yes, pilot Beta".
# Everything else is the clip run's config: rooms/medium_maze.json, respawn, told nothing, goal event slot, lr 3e-4,
# entropy 0.005, BPTT64 with 16 envs per minibatch, 4096-step episodes, no early stopping, seed 100, the same
# transfer targets. The clip run took 4 h 05 min with its final scoring.
#   sbatch --job-name=e8_lstm_beta_launcher --time=30:00:00 --ntasks=1 --cpus-per-task=1 --mem-per-cpu=2G \
#       --output=/cluster/scratch/eazevedo/semproj/e8_lstm_beta/launcher_%j.out scripts/e8_lstm_beta_pilot.sh
GROUP_NAME="e8_lstm_beta"
SEEDS=(100)                       # the clip run's seed
EPISODE=4096
TARGET_EPISODE=4096
LR=3e-4
GOAL_RADIUS=16
TIMEOUT=1440                      # min, as the pilot's LSTM-BPTT64
NOW=$(date +"%Y%m%d_%H%M%S")
STORAGE=${SCRATCH}/${GROUP_NAME}

# Keep W&B and Hydra off the home folder's file quota
export WANDB_DIR=${STORAGE}/wandb
export WANDB_CACHE_DIR=${STORAGE}/wandb/cache
export WANDB_DATA_DIR=${STORAGE}/wandb/data
mkdir -p "${WANDB_DIR}" "${WANDB_CACHE_DIR}" "${WANDB_DATA_DIR}"

join() { local IFS=","; echo "$*"; }

# The E8 maze since Nov 29, and the pilot's transfer targets
MAZE="rooms/medium_maze.json"
TARGETS="[$(cd "${PROJECT_ROOT}" && ls rooms/procgen/hard15x6_*.json rooms/procgen/perfect15x6_*.json \
    rooms/medium_maze.json rooms/hard_maze.json | grep -v "${MAZE}" | paste -sd, -)]"

cd "${PROJECT_ROOT}"
python scripts/train.py --multirun \
    hydra/launcher=euler \
    hydra.sweep.dir="${STORAGE}/multirun/${NOW}/A_nothing_lstm64_beta" \
    hydra.launcher.submitit_folder="${STORAGE}/logs/%j" \
    hydra.launcher.timeout_min="${TIMEOUT}" \
    hydra.launcher.mem_per_cpu=4G \
    backbone=lstm_backbone \
    backbone.bptt_window_size=64 \
    algorithm.minibatch_size=16 \
    algorithm.lr="${LR}" \
    env.action_type=continuous \
    head.action_bound=beta \
    env.room_path="${MAZE}" \
    env.on_goal=respawn \
    env.information.goal_event_slot=true \
    algorithm.early_stopping.enabled=false \
    env.range_type=fixed \
    env.max_range=1000 \
    "env.transfer.rooms=${TARGETS}" \
    env.transfer.max_steps="${TARGET_EPISODE}" \
    env.goal_radius="${GOAL_RADIUS}" \
    env.colour_mode=off \
    env.goal_mode=random \
    env.information.reserve_info_slots=true \
    env.information.goal_info=none \
    env.information.position_info=none \
    env.gamma=0.999 \
    algorithm.max_steps="${EPISODE}" \
    wandb.group="${GROUP_NAME}" \
    seed="$(join "${SEEDS[@]}")" \
    storage="${STORAGE}" \
    timestamp="${NOW}" \
    || echo "Some training jobs failed or hit the timeout" >&2
