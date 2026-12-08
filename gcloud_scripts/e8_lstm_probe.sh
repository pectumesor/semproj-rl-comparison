#!/usr/bin/env bash
# Google Cloud copy of scripts/e8_lstm_probe.sh, written by gcloud_scripts/convert_euler_scripts.sh: edit the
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

# E8 LSTM probe (spec: reports/E8 multi-goal episodes spec.md, section 7). In the action-head screen
# (timestamp 20261125_093539) the LSTM-BPTT256 starts like the MLP, turning gently, but by iteration 100 its
# deterministic action is a constant hard turn (|turn| 0.94, one direction) and its features barely change over time
# (std 0.024 against the MLP's 0.374): the head's bias learned "turn" before the LSTM learned to read the rays. The
# LSTMs also trained at 3x the MLPs' learning rate (3e-4 against 1e-4), and the entropy bonus then grew their std to
# 1.2-2.7 while every MLP's shrank to ~0.005. This probe asks whether the MLPs' learning rate, and dropping the
# entropy bonus, stop the early collapse:
#   tanh / clip head  x  entropy_coeff 0.005 (default) / 0,  all at lr 1e-4
# Reference: the screen's tanh LSTM seed 0 at lr 3e-4. Seed 0 only, the pilot's settings otherwise
# (rooms/procgen/hard15x6_00.json, arm A told its position, 4096-step episodes, goal event slot, no early stopping).
# The collapse shows by iteration 100, so each run is cut by the SLURM timeout after ~390 of its 1000 iterations
# (~0.69 min per iteration): n_iterations stays 1000 so the LR schedule matches the screen, and the timeout kills the
# job (hydra.launcher max_num_timeout 0, no requeue). It never reaches the final scoring, whose DTW needs 8G, so the
# jobs get 4G and all four run at once. Read iter_100 / iter_300 with turn_diag.py and the W&B eval curves.
#   sbatch -A active-grace-5160 -p cpun4s80 --job-name=e8_lstm_probe_launcher --time=08:00:00 --ntasks=1 --cpus-per-task=1 --mem-per-cpu=4G \
#       --output=/projects/active-grace-5160/results/semproj/e8_lstm_probe/launcher_%j.out gcloud_scripts/e8_lstm_probe.sh
GROUP_NAME="e8_lstm_probe"
SEEDS=(0)                         # screening seed
EPISODE=4096
LR=1e-4                           # the MLPs' learning rate in the pilot and the screen
GOAL_RADIUS=16
TIMEOUT=270                       # min, ~390 iterations of the LSTM-BPTT256
NOW=$(date +"%Y%m%d_%H%M%S")
ROOT_STORAGE=${SCRATCH}/${GROUP_NAME}

# Keep W&B and Hydra off the home folder's file quota
export WANDB_DIR=${ROOT_STORAGE}/wandb
export WANDB_CACHE_DIR=${ROOT_STORAGE}/wandb/cache
export WANDB_DATA_DIR=${ROOT_STORAGE}/wandb/data
mkdir -p "${WANDB_DIR}" "${WANDB_CACHE_DIR}" "${WANDB_DATA_DIR}"

join() { local IFS=","; echo "$*"; }

# The one E8 maze
MAZE="rooms/procgen/hard15x6_00.json"

# run <head> <entropy coefficient>. The run name doesn't carry the entropy coefficient, so each coefficient gets its
# own storage folder, or the two would write the same seed folder
run() {
    local head=$1 entropy=$2
    local storage=${ROOT_STORAGE}/ent_${entropy}
    python scripts/train.py --multirun \
        hydra/launcher=gcloud \
        hydra.sweep.dir="${storage}/multirun/${NOW}/${head}_lstm256" \
        hydra.launcher.submitit_folder="${storage}/logs/%j" \
        hydra.launcher.timeout_min="${TIMEOUT}" \
        hydra.launcher.mem_per_cpu=4G \
        backbone=lstm_backbone \
        backbone.bptt_window_size=256 \
        algorithm.minibatch_size=4 \
        algorithm.lr="${LR}" \
        algorithm.entropy_coeff="${entropy}" \
        env.action_type=continuous \
        head.action_bound="${head}" \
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
        storage="${storage}" \
        timestamp="${NOW}" \
        || echo "Some training jobs failed or hit the timeout (expected here)" >&2
}

cd "${PROJECT_ROOT}"
for head in tanh clip; do
    for entropy in 0.005 0; do
        run "${head}" "${entropy}" &
    done
done
wait
